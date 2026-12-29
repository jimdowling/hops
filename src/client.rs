// Copyright 2026 Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

//! HTTP transport to one REST server.
//!
//! Connections stay open between calls, the login goes with every request, and a request has a
//! deadline that runs from connecting to the last byte of the reply. A request is sent once:
//! `Failure` says whether it could have reached the server, which is what decides if sending it
//! again is safe.

use std::fmt;
use std::time::{Duration, Instant};

use base64::Engine as _;
use ureq::config::Config;
use ureq::http::Uri;
use ureq::tls::{PemItem, RootCerts, TlsConfig, TlsProvider};
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, NextTimeout, RustlsConnector, TcpConnector, Transport,
};

/// Largest reply read, in bytes. A reply is held in memory whole.
const REPLY_LIMIT: u64 = 1 << 30;

/// How long a wait for input lasts before the interrupt check is asked again.
const INTERRUPT_CHECK: Duration = Duration::from_millis(100);

/// How long an unused connection is kept: under the 60 seconds after which the server closes
/// one (`REST.IdleConnectionTimeoutS`).
const IDLE_AGE: Duration = Duration::from_secs(50);

/// Output up to this size waits for the next piece or for the wait for the reply.
const HOLD_LIMIT: usize = 4096;

/// What the socket's timeouts are rounded up to, for a write and for a read. The time that is
/// left of a deadline differs from one call to the next, and each new value would be a system
/// call. A read waits in slices of `INTERRUPT_CHECK`, so its step is that.
const WRITE_STEP: Duration = Duration::from_secs(1);
const READ_STEP: Duration = INTERRUPT_CHECK;

/// A connection that carried a reply this recently is taken to be open without asking: it
/// covers the question ureq asks when a reply is read, and a connection that is used at once.
const RECENTLY: Duration = Duration::from_millis(2);

const CA_AS_SERVER: &str = ": the server's own certificate is a CA certificate, as a self-signed \
    one from `openssl req -x509` is by default. Give the server a leaf certificate, one with \
    basicConstraints CA:FALSE";

#[derive(Debug)]
pub enum Failure {
    /// No connection was made, so nothing was sent.
    NotConnected(String),
    /// The server's certificate was not accepted, so nothing was sent. Another try ends the
    /// same way.
    NotTrusted(String),
    /// The request was sent, or partly sent, and no complete reply was read.
    NoReply(String),
    /// The interrupt check said to stop waiting.
    Interrupted,
    /// A reply with a status other than 200, and its body.
    Status(u16, Vec<u8>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Get,
    Post,
    Delete,
}

pub struct Options<'a> {
    /// User name and password of the MySQL user, sent as HTTP Basic with every request.
    pub credentials: Option<(&'a str, &'a str)>,
    /// Certificate authorities to verify the server against, as PEM. Without it, the Mozilla
    /// root certificates built into the library.
    pub ca_pem: Option<&'a [u8]>,
    pub verify: bool,
    /// Default deadline of a request.
    pub timeout: Duration,
    /// Most rows in one batch request.
    pub batch_rows: usize,
    /// Size in bytes at which a batch request is closed. One row larger than this is sent alone.
    pub batch_bytes: usize,
    /// Largest request in bytes that the server takes: a row that needs more is not sent.
    pub request_bytes: usize,
    /// Most idle connections kept open.
    pub max_idle: usize,
    /// Asked every `INTERRUPT_CHECK` while a request waits for input; true stops the wait.
    pub interrupted: fn() -> bool,
}

pub struct Client {
    agent: ureq::Agent,
    config: Config,
    interrupted: fn() -> bool,
    pub(crate) base: String,
    authorization: Option<String>,
    pub(crate) timeout: Duration,
    pub(crate) batch_rows: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) request_bytes: usize,
}

impl Client {
    /// `base_url` ends with the API version, as `https://host:4406/0.1.0`.
    pub fn new(base_url: &str, options: Options) -> Result<Self, String> {
        let authorization = match options.credentials {
            Some((user, _)) if user.is_empty() || user.contains(':') => {
                return Err("a user name is not empty and holds no colon".to_string());
            }
            Some((user, password)) => Some(format!(
                "Basic {}",
                base64::engine::general_purpose::STANDARD.encode(format!("{user}:{password}"))
            )),
            None => None,
        };
        if options.batch_rows == 0 {
            return Err("a batch holds at least one row".to_string());
        }
        if authorization.is_some() && !encrypted_or_local(base_url) {
            return Err(format!(
                "a login is sent only over TLS, or to this machine: {base_url} is neither"
            ));
        }
        let mut tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .disable_verification(!options.verify);
        if let (true, Some(pem)) = (options.verify, options.ca_pem) {
            let certificates: Vec<_> = ureq::tls::parse_pem(pem)
                .filter_map(|item| match item {
                    Ok(PemItem::Certificate(certificate)) => Some(certificate),
                    _ => None,
                })
                .collect();
            if certificates.is_empty() {
                return Err("the CA file holds no certificate".to_string());
            }
            tls = tls.root_certs(RootCerts::new_with_certs(&certificates));
        }
        let max_idle = options.max_idle.max(1);
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            // A redirect is answered as the status it is: the login goes to no other address.
            .max_redirects(0)
            // No proxy from the environment either, for the same reason.
            .proxy(None)
            .max_idle_connections_per_host(max_idle)
            .max_idle_connections(max_idle)
            .max_idle_age(IDLE_AGE)
            // The usual deadline is the agent's: a request with a configuration of its own
            // makes its connection with a new TLS configuration, which resumes no session.
            .timeout_global(Some(options.timeout))
            .tls_config(tls.build())
            .build();
        Ok(Client {
            agent: agent(&config, options.interrupted),
            config,
            interrupted: options.interrupted,
            base: base_url.trim_end_matches('/').to_string(),
            authorization,
            timeout: options.timeout,
            batch_rows: options.batch_rows,
            batch_bytes: options.batch_bytes,
            request_bytes: options.request_bytes,
        })
    }

    /// The same client without a connection. For a child process after a fork: the
    /// connections of this one are the parent's, and two processes on one TLS connection
    /// break it for both.
    pub fn reopened(&self) -> Client {
        Client {
            agent: agent(&self.config, self.interrupted),
            config: self.config.clone(),
            interrupted: self.interrupted,
            base: self.base.clone(),
            authorization: self.authorization.clone(),
            timeout: self.timeout,
            batch_rows: self.batch_rows,
            batch_bytes: self.batch_bytes,
            request_bytes: self.request_bytes,
        }
    }

    /// Sends one request and returns the body of a 200 reply. `path` starts with a slash and
    /// follows the API version. `deadline` bounds the whole call.
    pub fn send(
        &self,
        method: Method,
        path: &str,
        body: &[u8],
        deadline: Duration,
    ) -> Result<Vec<u8>, Failure> {
        let url = format!("{}{path}", self.base);
        let sent = match method {
            Method::Get => self.prepare(self.agent.get(&url), deadline).call(),
            Method::Post => self
                .prepare(self.agent.post(&url), deadline)
                .header("Content-Type", "application/json")
                .send(body),
            Method::Delete => self
                .prepare(self.agent.delete(&url), deadline)
                .force_send_body()
                .header("Content-Type", "application/json")
                .send(body),
        };
        let mut response = sent.map_err(failure)?;
        let status = response.status().as_u16();
        let body = response
            .body_mut()
            .with_config()
            .limit(REPLY_LIMIT)
            .read_to_vec()
            .map_err(failure)?;
        if status == 200 {
            Ok(body)
        } else {
            Err(Failure::Status(status, body))
        }
    }

    fn prepare<B>(
        &self,
        request: ureq::RequestBuilder<B>,
        deadline: Duration,
    ) -> ureq::RequestBuilder<B> {
        // The server compresses a large reply for a client that accepts it; this reads none.
        let mut request = request.header("Accept-Encoding", "identity");
        if let Some(authorization) = &self.authorization {
            request = request.header("Authorization", authorization);
        }
        if deadline == self.timeout {
            return request;
        }
        request.config().timeout_global(Some(deadline)).build()
    }
}

fn agent(config: &Config, interrupted: fn() -> bool) -> ureq::Agent {
    // ureq's own chain without its proxies, which the configuration turns off, and with the
    // socket's timeouts rounded under TLS: the TLS layer works out what is left of a deadline
    // again for every read and write.
    let connector =
        ().chain(TcpConnector::default())
            .chain(Pacing)
            .chain(RustlsConnector::default());
    let connecting = Connecting {
        connector,
        resolver: DefaultResolver::default(),
        interrupted,
    };
    ureq::Agent::with_parts(config.clone(), connecting, OnConnect)
}

/// Whether what is sent to `base_url` is encrypted, or does not leave this machine.
fn encrypted_or_local(base_url: &str) -> bool {
    let Ok(uri) = base_url.parse::<Uri>() else {
        return false;
    };
    let host = uri.host().unwrap_or("");
    let host = host.trim_start_matches('[').trim_end_matches(']');
    uri.scheme_str() == Some("https")
        || host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

fn failure(error: ureq::Error) -> Failure {
    match error {
        ureq::Error::Other(inner) if inner.is::<NotConnected>() => {
            Failure::NotConnected(inner.to_string())
        }
        ureq::Error::Other(inner) if inner.is::<NotTrusted>() => {
            Failure::NotTrusted(inner.to_string())
        }
        ureq::Error::Other(inner) if inner.is::<Interrupted>() => Failure::Interrupted,
        // The address could not be used at all.
        ureq::Error::BadUri(_) | ureq::Error::Http(_) => Failure::NotConnected(error.to_string()),
        other => Failure::NoReply(other.to_string()),
    }
}

/// Why `Connecting` produced no connection.
#[derive(Debug)]
struct NotConnected(String);

impl fmt::Display for NotConnected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotConnected {}

/// The TLS library's refusal of the server's certificate.
#[derive(Debug)]
struct NotTrusted(String);

impl fmt::Display for NotTrusted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotTrusted {}

#[derive(Debug)]
struct Interrupted;

impl fmt::Display for Interrupted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the wait for the reply was interrupted")
    }
}

impl std::error::Error for Interrupted {}

/// The agent's resolver, which looks nothing up and leaves the lookup to `Connecting`.
///
/// ureq asks its resolver on every call, before it looks in its pool, and with a deadline set
/// the default resolver starts a thread for each lookup. A call on a pooled connection needs
/// neither.
#[derive(Debug)]
struct OnConnect;

impl Resolver for OnConnect {
    fn resolve(
        &self,
        _uri: &Uri,
        _config: &Config,
        _timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        Ok(self.empty())
    }
}

/// ureq's connector with the host lookup in front of it.
///
/// ureq calls it only for a new connection, and it returns once TCP and TLS are set up. Every
/// error from here therefore means that no byte of the request left, and is marked so.
#[derive(Debug)]
struct Connecting<C> {
    connector: C,
    resolver: DefaultResolver,
    interrupted: fn() -> bool,
}

impl<C: Connector<()>> Connector<()> for Connecting<C> {
    type Out = Box<dyn Transport>;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<()>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        let connected = self
            .resolver
            .resolve(details.uri, details.config, details.timeout)
            .and_then(|addrs| {
                let looked_up = ConnectionDetails {
                    addrs,
                    now: (details.current_time)(),
                    resolver: &self.resolver,
                    uri: details.uri,
                    config: details.config,
                    request_level: details.request_level,
                    timeout: details.timeout,
                    current_time: details.current_time.clone(),
                    run_connector: details.run_connector.clone(),
                    register_shutdown: details.register_shutdown.clone(),
                };
                self.connector.connect(&looked_up, chained)
            });
        match connected {
            Ok(transport) => Ok(transport.map(|inner| {
                Box::new(Observed {
                    inner: Box::new(inner),
                    interrupted: self.interrupted,
                    held: Vec::new(),
                    heard: None,
                }) as Box<dyn Transport>
            })),
            Err(error) => {
                let mut reason = error.to_string();
                // How the TLS library names the refusal of a server certificate that is a CA.
                if reason.contains("CaUsedAsEndEntity") {
                    reason.push_str(CA_AS_SERVER);
                }
                // How the TLS library starts every refusal of a certificate.
                if reason.contains("invalid peer certificate") {
                    return Err(ureq::Error::Other(Box::new(NotTrusted(reason))));
                }
                Err(ureq::Error::Other(Box::new(NotConnected(reason))))
            }
        }
    }
}

/// `timeout` with what is left rounded up to a multiple of `step`. A deadline that has passed
/// stays passed.
fn rounded(timeout: NextTimeout, step: Duration) -> NextTimeout {
    if timeout.after.is_not_happening() || timeout.after.is_zero() {
        return timeout;
    }
    let steps = timeout.after.as_nanos().div_ceil(step.as_nanos());
    NextTimeout {
        after: step
            .saturating_mul(u32::try_from(steps).unwrap_or(u32::MAX))
            .into(),
        ..timeout
    }
}

/// Puts `Paced` around the connection that the connector before it made.
#[derive(Debug)]
struct Pacing;

impl<In: Transport> Connector<In> for Pacing {
    type Out = Paced<In>;

    fn connect(
        &self,
        _details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        Ok(chained.map(|inner| Paced { inner }))
    }
}

/// A connection that is given rounded timeouts, so that it sets the socket's only when they
/// change by a step.
#[derive(Debug)]
struct Paced<T> {
    inner: T,
}

impl<T: Transport> Transport for Paced<T> {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.inner.buffers()
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        self.inner
            .transmit_output(amount, rounded(timeout.for_write(), WRITE_STEP))
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        self.inner
            .await_input(rounded(timeout.for_read(), READ_STEP))
    }

    fn is_open(&mut self) -> bool {
        self.inner.is_open()
    }

    fn is_tls(&self) -> bool {
        self.inner.is_tls()
    }
}

/// A connection whose wait for input stops when `interrupted` says so, and that spends no
/// system call a request does not need.
#[derive(Debug)]
struct Observed {
    inner: Box<dyn Transport>,
    interrupted: fn() -> bool,
    /// The head of a request, kept until its body or the wait for the reply. ureq hands over
    /// the two one after the other, and each would be a TLS record and a packet of its own.
    held: Vec<u8>,
    /// When input last arrived.
    heard: Option<Instant>,
}

impl Observed {
    /// Sends what is held.
    fn release(&mut self, timeout: NextTimeout) -> Result<(), ureq::Error> {
        while !self.held.is_empty() {
            let output = self.inner.buffers().output();
            let amount = self.held.len().min(output.len());
            output[..amount].copy_from_slice(&self.held[..amount]);
            self.held.drain(..amount);
            self.inner.transmit_output(amount, timeout)?;
        }
        Ok(())
    }
}

impl Transport for Observed {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.inner.buffers()
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        if self.held.is_empty() && amount <= HOLD_LIMIT {
            let output = self.inner.buffers().output();
            self.held.extend_from_slice(&output[..amount]);
            return Ok(());
        }
        let held = self.held.len();
        let output = self.inner.buffers().output();
        if held + amount <= output.len() {
            // Behind what is held, in one piece.
            output.copy_within(..amount, held);
            output[..held].copy_from_slice(&self.held);
            self.held.clear();
            return self.inner.transmit_output(held + amount, timeout);
        }
        let piece = output[..amount].to_vec();
        self.release(timeout)?;
        self.inner.buffers().output()[..amount].copy_from_slice(&piece);
        self.inner.transmit_output(amount, timeout)
    }

    /// Waits in slices of `INTERRUPT_CHECK`, asking `interrupted` between them. A read that
    /// times out leaves the connection as it was, so the next slice goes on with it.
    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        self.release(timeout)?;
        let timeout = timeout.for_read();
        let deadline = (!timeout.after.is_not_happening()).then(|| Instant::now() + *timeout.after);
        loop {
            let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            let slice = NextTimeout {
                after: left
                    .map_or(INTERRUPT_CHECK, |l| l.min(INTERRUPT_CHECK))
                    .into(),
                per_read: None,
                ..timeout
            };
            match self.inner.await_input(slice) {
                Err(ureq::Error::Timeout(_)) if left.is_none_or(|l| l > INTERRUPT_CHECK) => {
                    if (self.interrupted)() {
                        return Err(ureq::Error::Other(Box::new(Interrupted)));
                    }
                }
                other => {
                    if matches!(other, Ok(true)) {
                        self.heard = Some(Instant::now());
                    }
                    return other;
                }
            }
        }
    }

    /// ureq asks before and after every request, and the answer costs three system calls.
    fn is_open(&mut self) -> bool {
        if !self.held.is_empty() {
            // A request that was not sent whole: its connection carries no other.
            return false;
        }
        if self.heard.is_some_and(|at| at.elapsed() < RECENTLY) {
            return true;
        }
        self.inner.is_open()
    }

    fn is_tls(&self) -> bool {
        self.inner.is_tls()
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! A server on a local port that answers from a list of replies and keeps what it was sent.

    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;

    #[derive(Clone, Debug, Default)]
    pub struct Request {
        /// The request line, as `POST /0.1.0/batch HTTP/1.1`.
        pub line: String,
        /// Header lines in lower case.
        pub headers: Vec<String>,
        pub body: String,
    }

    impl Request {
        pub fn json(&self) -> serde_json::Value {
            serde_json::from_str(&self.body).unwrap()
        }
    }

    pub enum Reply {
        Status(u16, String),
        /// Read the request, then close the connection without a word.
        Hangup,
        /// Answer after this long.
        Slow(Duration, u16, String),
    }

    pub fn ok(body: &str) -> Reply {
        Reply::Status(200, body.to_string())
    }

    pub struct Server {
        pub port: u16,
        pub requests: Arc<Mutex<Vec<Request>>>,
        pub connections: Arc<AtomicUsize>,
    }

    impl Server {
        /// Answers one request per reply, in order, over as many connections as the client opens.
        pub fn start(replies: Vec<Reply>) -> Server {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let connections = Arc::new(AtomicUsize::new(0));
            let (seen, accepted) = (Arc::clone(&requests), Arc::clone(&connections));
            std::thread::spawn(move || {
                let mut replies = replies.into_iter();
                for stream in listener.incoming().flatten() {
                    accepted.fetch_add(1, Ordering::SeqCst);
                    let mut reader = BufReader::new(stream);
                    while let Some(request) = read_request(&mut reader) {
                        seen.lock().unwrap().push(request);
                        let (status, body) = match replies.next() {
                            Some(Reply::Status(status, body)) => (status, body),
                            Some(Reply::Slow(delay, status, body)) => {
                                std::thread::sleep(delay);
                                (status, body)
                            }
                            Some(Reply::Hangup) | None => break,
                        };
                        let head = format!(
                            "HTTP/1.1 {status} Reply\r\nContent-Length: {}\r\n\r\n",
                            body.len()
                        );
                        let stream = reader.get_mut();
                        if stream.write_all(head.as_bytes()).is_err()
                            || stream.write_all(body.as_bytes()).is_err()
                        {
                            break;
                        }
                    }
                }
            });
            Server {
                port,
                requests,
                connections,
            }
        }

        pub fn client(&self) -> Client {
            self.client_with(Duration::from_secs(5), 256, 1 << 19, || false)
        }

        pub fn client_with(
            &self,
            timeout: Duration,
            batch_rows: usize,
            batch_bytes: usize,
            interrupted: fn() -> bool,
        ) -> Client {
            client_to(
                &format!("http://127.0.0.1:{}/0.1.0", self.port),
                timeout,
                batch_rows,
                batch_bytes,
                interrupted,
            )
        }

        pub fn requests(&self) -> Vec<Request> {
            self.requests.lock().unwrap().clone()
        }
    }

    pub fn client_to(
        base_url: &str,
        timeout: Duration,
        batch_rows: usize,
        batch_bytes: usize,
        interrupted: fn() -> bool,
    ) -> Client {
        Client::new(
            base_url,
            Options {
                credentials: Some(("app", "secret")),
                ca_pem: None,
                verify: true,
                timeout,
                batch_rows,
                batch_bytes,
                request_bytes: 1 << 20,
                max_idle: 2,
                interrupted,
            },
        )
        .unwrap()
    }

    /// A port nothing listens on. Not one that was bound and given back: a server of a test
    /// that runs at the same time can get that one.
    pub fn closed_port() -> u16 {
        1
    }

    fn read_request(reader: &mut BufReader<std::net::TcpStream>) -> Option<Request> {
        let mut request = Request::default();
        if reader.read_line(&mut request.line).ok()? == 0 {
            return None;
        }
        request.line = request.line.trim_end().to_string();
        let mut length = 0;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).ok()? == 0 {
                return None;
            }
            let line = line.trim_end().to_ascii_lowercase();
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.strip_prefix("content-length:") {
                length = value.trim().parse().unwrap();
            }
            request.headers.push(line);
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).ok()?;
        request.body = String::from_utf8(body).unwrap();
        Some(request)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::testing::*;
    use super::*;

    const WAIT: Duration = Duration::from_secs(5);

    #[test]
    fn a_request_carries_the_login_and_the_body() {
        let server = Server::start(vec![ok("{\"a\":1}")]);
        let reply = server
            .client()
            .send(Method::Post, "/batch", b"{\"x\":2}", WAIT);
        assert_eq!(reply.unwrap(), b"{\"a\":1}");
        let request = &server.requests()[0];
        assert_eq!(request.line, "POST /0.1.0/batch HTTP/1.1");
        assert_eq!(request.body, "{\"x\":2}");
        for header in [
            "authorization: Basic YXBwOnNlY3JldA==",
            "content-type: application/json",
            "accept-encoding: identity",
        ] {
            let header = header.to_ascii_lowercase();
            assert!(request.headers.contains(&header), "{:?}", request.headers);
        }
    }

    #[test]
    fn a_delete_carries_its_body_and_a_get_has_none() {
        let server = Server::start(vec![ok("{}"), ok("")]);
        let client = server.client();
        client
            .send(Method::Delete, "/batchdelete", b"{\"x\":1}", WAIT)
            .unwrap();
        client.send(Method::Get, "/ping", b"", WAIT).unwrap();
        let requests = server.requests();
        assert_eq!(requests[0].line, "DELETE /0.1.0/batchdelete HTTP/1.1");
        assert_eq!(requests[0].body, "{\"x\":1}");
        assert_eq!(requests[1].line, "GET /0.1.0/ping HTTP/1.1");
        assert_eq!(requests[1].body, "");
        assert_eq!(server.connections.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn another_status_than_200_comes_back_with_its_body() {
        let server = Server::start(vec![Reply::Status(409, "exists".to_string())]);
        match server
            .client()
            .send(Method::Post, "/batchwrite", b"{}", WAIT)
        {
            Err(Failure::Status(409, body)) => assert_eq!(body, b"exists"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_redirect_is_not_followed() {
        let server = Server::start(vec![Reply::Status(307, String::new())]);
        let reply = server.client().send(Method::Post, "/batch", b"{}", WAIT);
        assert!(matches!(reply, Err(Failure::Status(307, _))), "{reply:?}");
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn a_request_goes_out_in_one_piece() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let first = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut piece = vec![0; 65536];
            // What the first read returns: with the head sent ahead of the body, the head.
            let length = stream.read(&mut piece).unwrap();
            stream
                .write_all(b"HTTP/1.1 200 Reply\r\nContent-Length: 2\r\n\r\n{}")
                .unwrap();
            String::from_utf8_lossy(&piece[..length]).into_owned()
        });
        let client = client_to(
            &format!("http://127.0.0.1:{port}/0.1.0"),
            WAIT,
            256,
            1 << 19,
            || false,
        );
        let body = b"{\"operations\":[]}";
        assert_eq!(
            client.send(Method::Post, "/batch", body, WAIT).unwrap(),
            b"{}"
        );
        let piece = first.join().unwrap();
        assert!(
            piece.starts_with("POST /0.1.0/batch HTTP/1.1\r\n"),
            "{piece}"
        );
        assert!(piece.ends_with("\r\n\r\n{\"operations\":[]}"), "{piece}");
    }

    #[test]
    fn a_request_without_a_body_and_a_large_one_arrive_whole() {
        let large = format!("[{}]", "7,".repeat(200_000) + "7");
        let server = Server::start(vec![ok("{}"), ok("{}"), ok("{}")]);
        let client = server.client();
        client.send(Method::Get, "/ping", b"", WAIT).unwrap();
        client
            .send(Method::Post, "/batch", large.as_bytes(), WAIT)
            .unwrap();
        client.send(Method::Post, "/batch", b"{}", WAIT).unwrap();
        let requests = server.requests();
        assert_eq!(requests[0].line, "GET /0.1.0/ping HTTP/1.1");
        assert_eq!(requests[1].body, large);
        assert_eq!(requests[2].body, "{}");
        assert_eq!(server.connections.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_reopened_client_has_connections_of_its_own() {
        let server = Server::start(vec![ok("{}"), ok("{}")]);
        let client = server.client();
        client.send(Method::Get, "/ping", b"", WAIT).unwrap();
        let reopened = client.reopened();
        // The server answers one connection at a time: the first has to end for the second.
        drop(client);
        reopened.send(Method::Get, "/ping", b"", WAIT).unwrap();
        assert_eq!(server.connections.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_refused_connection_sent_nothing() {
        let client = client_to(
            &format!("http://127.0.0.1:{}/0.1.0", closed_port()),
            WAIT,
            256,
            1 << 19,
            || false,
        );
        let reply = client.send(Method::Post, "/batchwrite", b"{}", WAIT);
        assert!(matches!(reply, Err(Failure::NotConnected(_))), "{reply:?}");
    }

    #[test]
    fn a_failed_tls_handshake_sent_nothing() {
        // A server that speaks plain HTTP, reached over https.
        let server = Server::start(vec![ok("{}")]);
        let client = client_to(
            &format!("https://127.0.0.1:{}/0.1.0", server.port),
            WAIT,
            256,
            1 << 19,
            || false,
        );
        let reply = client.send(Method::Post, "/batchwrite", b"{\"secret\":1}", WAIT);
        assert!(matches!(reply, Err(Failure::NotConnected(_))), "{reply:?}");
        assert!(
            server
                .requests()
                .iter()
                .all(|request| !request.body.contains("secret"))
        );
    }

    #[test]
    fn a_connection_closed_before_the_reply_is_no_reply() {
        let server = Server::start(vec![Reply::Hangup]);
        let reply = server
            .client()
            .send(Method::Post, "/batchwrite", b"{}", WAIT);
        assert!(matches!(reply, Err(Failure::NoReply(_))), "{reply:?}");
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn the_deadline_bounds_the_whole_call() {
        let server = Server::start(vec![Reply::Slow(
            Duration::from_secs(3),
            200,
            "{}".to_string(),
        )]);
        let started = Instant::now();
        let reply = server
            .client()
            .send(Method::Post, "/batch", b"{}", Duration::from_millis(350));
        assert!(matches!(reply, Err(Failure::NoReply(_))), "{reply:?}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn a_wait_longer_than_one_check_still_gets_its_reply() {
        let server = Server::start(vec![Reply::Slow(
            Duration::from_millis(350),
            200,
            "{}".to_string(),
        )]);
        let reply = server.client().send(Method::Post, "/batch", b"{}", WAIT);
        assert_eq!(reply.unwrap(), b"{}");
    }

    #[test]
    fn a_wait_stops_when_interrupted() {
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        fn second_time() -> bool {
            ASKED.fetch_add(1, Ordering::SeqCst) >= 1
        }
        let server = Server::start(vec![Reply::Slow(
            Duration::from_secs(3),
            200,
            "{}".to_string(),
        )]);
        let client = server.client_with(WAIT, 256, 1 << 19, second_time);
        let started = Instant::now();
        let reply = client.send(Method::Post, "/batch", b"{}", WAIT);
        assert!(matches!(reply, Err(Failure::Interrupted)), "{reply:?}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn a_login_needs_a_user_name_without_a_colon() {
        let options = |user: &'static str| Options {
            credentials: Some((user, "secret")),
            ca_pem: None,
            verify: true,
            timeout: WAIT,
            batch_rows: 1,
            batch_bytes: 1,
            request_bytes: 1,
            max_idle: 1,
            interrupted: || false,
        };
        assert!(Client::new("https://db.example:4406/0.1.0", options("a:b")).is_err());
        assert!(Client::new("https://db.example:4406/0.1.0", options("")).is_err());
        assert!(Client::new("https://db.example:4406/0.1.0", options("app")).is_ok());
    }

    /// A TLS server on a local port with a self-signed certificate for the name `localhost`,
    /// which answers each connection's first request with an empty 200. Returns its port and
    /// its certificate as PEM.
    fn tls_server(is_ca: rcgen::IsCa) -> (u16, String) {
        use std::io::{Read, Write};
        let mut params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        params.is_ca = is_ca;
        let key = rcgen::KeyPair::generate().unwrap();
        let certificate = params.self_signed(&key).unwrap();
        let key = rustls::pki_types::PrivatePkcs8KeyDer::from(key.serialize_der());
        let provider = rustls::crypto::aws_lc_rs::default_provider();
        let config = rustls::ServerConfig::builder_with_provider(provider.into())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![certificate.der().clone()], key.into())
            .unwrap();
        let config = std::sync::Arc::new(config);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let Ok(connection) = rustls::ServerConnection::new(config.clone()) else {
                    continue;
                };
                let mut stream = rustls::StreamOwned::new(connection, stream);
                let mut request = [0u8; 4096];
                // The read fails when the client turned the certificate down.
                if stream.read(&mut request).is_ok() {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });
        (port, certificate.pem())
    }

    fn ping_over_tls(
        host: &str,
        port: u16,
        ca_pem: Option<&str>,
        verify: bool,
    ) -> Result<Vec<u8>, Failure> {
        let options = Options {
            credentials: Some(("app", "secret")),
            ca_pem: ca_pem.map(str::as_bytes),
            verify,
            timeout: WAIT,
            batch_rows: 1,
            batch_bytes: 1,
            request_bytes: 1,
            max_idle: 1,
            interrupted: || false,
        };
        Client::new(&format!("https://{host}:{port}/0.1.0"), options)
            .unwrap()
            .send(Method::Get, "/ping", b"", WAIT)
    }

    #[test]
    fn a_server_is_verified_against_the_certificates_given() {
        let (port, pem) = tls_server(rcgen::IsCa::NoCa);
        assert_eq!(
            ping_over_tls("localhost", port, Some(&pem), true).unwrap(),
            b""
        );
        // No authority the library has built in issued it.
        let unknown = ping_over_tls("localhost", port, None, true);
        assert!(
            matches!(unknown, Err(Failure::NotTrusted(_))),
            "{unknown:?}"
        );
        // The certificate names localhost, not this address.
        let misnamed = ping_over_tls("127.0.0.1", port, Some(&pem), true);
        assert!(
            matches!(misnamed, Err(Failure::NotTrusted(_))),
            "{misnamed:?}"
        );
        let (_, other) = tls_server(rcgen::IsCa::NoCa);
        let wrong = ping_over_tls("localhost", port, Some(&other), true);
        assert!(matches!(wrong, Err(Failure::NotTrusted(_))), "{wrong:?}");
    }

    #[test]
    fn verification_can_be_turned_off() {
        let (port, _) = tls_server(rcgen::IsCa::NoCa);
        assert_eq!(ping_over_tls("127.0.0.1", port, None, false).unwrap(), b"");
    }

    #[test]
    fn a_ca_certificate_is_not_accepted_as_a_servers_own() {
        let (port, pem) = tls_server(rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained));
        match ping_over_tls("localhost", port, Some(&pem), true) {
            Err(Failure::NotTrusted(reason)) => {
                assert!(
                    reason.contains("Give the server a leaf certificate"),
                    "{reason}"
                )
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_login_goes_only_over_tls_or_to_this_machine() {
        let options = |credentials| Options {
            credentials,
            ca_pem: None,
            verify: true,
            timeout: WAIT,
            batch_rows: 1,
            batch_bytes: 1,
            request_bytes: 1,
            max_idle: 1,
            interrupted: || false,
        };
        let login = Some(("app", "secret"));
        assert!(Client::new("http://db.example:4406/0.1.0", options(login)).is_err());
        assert!(Client::new("http://10.0.0.7:4406/0.1.0", options(login)).is_err());
        assert!(Client::new("http://db.example:4406/0.1.0", options(None)).is_ok());
        for address in [
            "https://db.example:4406/0.1.0",
            "http://localhost:4406/0.1.0",
            "http://127.0.0.1:4406/0.1.0",
            "http://[::1]:4406/0.1.0",
        ] {
            assert!(Client::new(address, options(login)).is_ok(), "{address}");
        }
    }

    #[test]
    fn a_ca_file_without_a_certificate_is_refused() {
        let options = Options {
            credentials: None,
            ca_pem: Some(b"not a certificate"),
            verify: true,
            timeout: WAIT,
            batch_rows: 1,
            batch_bytes: 1,
            request_bytes: 1,
            max_idle: 1,
            interrupted: || false,
        };
        assert!(Client::new("https://db.example:4406/0.1.0", options).is_err());
    }
}
