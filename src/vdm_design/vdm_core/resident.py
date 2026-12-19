"""Serial requests from Astrolabe, preserving the CLI argument and status contract."""
from contextlib import redirect_stdout, redirect_stderr
import json
import logging
import sys
from time import perf_counter
import traceback


def serve(main):
    for line in sys.stdin:
        request = json.loads(line)
        start = perf_counter()
        with open(request["log"], "w") as output, redirect_stdout(output), redirect_stderr(output):
            # The CLI's logging stream was created before the first request.
            handlers = [h for h in logging.getLogger().handlers if type(h) is logging.StreamHandler]
            streams = [h.setStream(output) for h in handlers]
            try:
                result = main(request["argv"])
            except (Exception, SystemExit):
                traceback.print_exc()
                result = 1
            finally:
                for handler, original in zip(handlers, streams):
                    handler.setStream(original)
        print("VDM_RESULT " + json.dumps(dict(returncode=result, seconds=perf_counter()-start)), flush=True)
