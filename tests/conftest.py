"""In CI (CI_NO_SKIPS=1) a skipped test fails the run: the PostgreSQL race test and the
Tesseract OCR test skip locally when their service is missing, but in CI they must really run."""
import os


def pytest_sessionfinish(session, exitstatus):
    if not os.environ.get("CI_NO_SKIPS"):
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter else []
    if skipped and session.exitstatus == 0:
        reporter.write_line(f"CI_NO_SKIPS: {len(skipped)} test(s) skipped; failing the run.", red=True)
        session.exitstatus = 1
