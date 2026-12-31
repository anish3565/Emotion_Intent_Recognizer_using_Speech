import os

import httpx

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


def test_the_running_app_serves_the_project_logo():
    _, url, _ = app.iface.launch(prevent_thread_lock=True, **app.LAUNCH_OPTIONS)
    try:
        served = httpx.get(url + "favicon.ico", timeout=30).content
    finally:
        app.iface.close()
    with open(os.path.join(os.path.dirname(app.__file__), "assets", "logo.svg"), "rb") as f:
        assert served == f.read()


def test_title_is_short_enough_for_a_home_screen_and_claims_no_more_than_measured():
    assert app.iface.title == "🎙️ Speech Emotion + Intent"


def test_description_does_not_claim_multilingual_support():
    assert "multilingual" not in app.iface.description.lower()
