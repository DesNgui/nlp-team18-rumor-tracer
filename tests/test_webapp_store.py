"""Store.load must be safe when several requests arrive together on a fresh server."""
import threading

import pytest

pytest.importorskip("fastapi")
from rumor_tracer import sheet  # noqa: E402
from rumor_tracer.api import app as api_app  # noqa: E402
from test_webapp import _book  # noqa: E402  (pytest puts tests/ on sys.path)


def test_store_load_is_thread_safe(tmp_path):
    """The page asks for several endpoints at once. Two loads used to interleave, and one could read hops before
    root_similarity was added (KeyError 'root_similarity' on the first page load)."""
    s, h, r = sheet.convert(_book())
    sheet.write(s, h, r, tmp_path)
    for _ in range(20):
        store = api_app.Store(tmp_path)
        errors = []

        def hit():
            try:
                store.load()
                assert all("root_similarity" in hop for hop in store.hops)
            except Exception as e:  # noqa: BLE001  (collect, then fail the test)
                errors.append(e)

        threads = [threading.Thread(target=hit) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors and len(store.hops) == 8
