# Jev browser run
import argparse, json

from typesafe_sdk import TypeSafeClient
from typesafe_computer_use.writer import make_writer
from typesafe_computer_use.browser.cdp import Chrome
from typesafe_computer_use.browser.report import RunFolder
from typesafe_computer_use.browser.runner import run_goal
from typesafe_computer_use.calls import Calls, MeteredClassifier


# Token-capped classifier
class CappedClassifier(MeteredClassifier):
    def __init__(self, client, calls, max_tokens):
        super().__init__(client, calls)
        self.max_tokens = max_tokens

    def system_one(self, **request):
        n = len(json.dumps(request, default=str)) // 4
        if n > self.max_tokens:
            raise RuntimeError(f"token cap: ~{n} > {self.max_tokens}")
        return super().system_one(**request)


# Entry point
def main():
    p = argparse.ArgumentParser(description="jev browser run, metered and capped")
    p.add_argument("--url", required=True)
    p.add_argument("--goal", required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--min-confidence", type=float, default=0.4)
    p.add_argument("--max-tokens", type=int, default=20000)
    p.add_argument("--runs", default="data/jev_runs")
    a = p.parse_args()

    calls = Calls()
    folder = RunFolder.create(a.runs)
    out = {"goal": a.goal, "url": a.url, "outcome": "crashed", "url_after": a.url, "steps": 0, "error": None}
    try:
        with Chrome() as chrome, chrome.attach() as session, TypeSafeClient() as raw:
            try:
                r = run_goal(session, CappedClassifier(raw, calls, a.max_tokens), a.goal,
                             start_url=a.url, max_steps=a.steps, min_confidence=a.min_confidence,
                             writer=make_writer(), runfolder=folder)
                out.update(outcome=r.outcome, url_after=r.url_after, steps=len(r.steps))
            except Exception as e:
                out["error"] = f"{type(e).__name__}: {e}"
                try:
                    out["url_after"] = str(session.evaluate("location.href") or a.url)
                except Exception:
                    pass
    except Exception as e:
        if out["error"] is None:
            out["error"] = f"{type(e).__name__}: {e}"
    out["usage"] = calls.tokens()
    out["run_folder"] = str(folder.root)
    (folder.root / "usage.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


# Run as a script
if __name__ == "__main__":
    main()
