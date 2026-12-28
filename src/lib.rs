// Copyright 2026 Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

//! REST client for RonDB's REST server and conversion between Arrow and its JSON.

pub mod client;
pub mod convert;
pub mod ops;
#[cfg(feature = "python")]
mod python;
pub mod reply;
