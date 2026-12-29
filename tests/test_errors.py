# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import copy
import pickle

import pytest

from hops import errors


@pytest.mark.parametrize("kind", [errors.RonDBError, errors.AuthError, errors.UnavailableError])
def test_a_request_error_survives_the_way_out_of_a_worker_process(kind):
    error = kind(503, "busy")
    error.failed = [(2, 503)]
    for copied in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert type(copied) is kind
        assert (copied.status, copied.message, copied.failed) == (503, "busy", [(2, 503)])
        assert str(copied) == "503: busy"
