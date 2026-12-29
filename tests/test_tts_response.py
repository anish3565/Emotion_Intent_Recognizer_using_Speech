import os
import time

import tts_response


def test_each_request_gets_its_own_reply_file():
    first = tts_response.generate_tts("Hello.")
    second = tts_response.generate_tts("Goodbye.")
    assert first != second
    assert os.path.getsize(first) > 0 and os.path.getsize(second) > 0


def test_old_reply_files_are_removed():
    old = tts_response.generate_tts("Old reply.")
    two_hours_ago = time.time() - 2 * 60 * 60
    os.utime(old, (two_hours_ago, two_hours_ago))
    tts_response.generate_tts("New reply.")
    assert not os.path.exists(old)
