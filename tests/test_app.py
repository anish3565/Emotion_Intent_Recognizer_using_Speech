import os

import app


def test_no_audio_fills_every_output():
    result = app.analyze(None)
    assert len(result) == len(app.iface.output_components)
    assert result[0] == "No audio received"


def test_visitor_recordings_are_not_saved_by_a_flag_button():
    assert app.iface.flagging_mode == "never"


def test_example_clips_exist():
    assert app.EXAMPLES
    assert all(os.path.isfile(path) for path in app.EXAMPLES)
