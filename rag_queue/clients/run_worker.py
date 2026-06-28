from rq import SimpleWorker
from rq.timeouts import BaseDeathPenalty
from rag_queue.clients.rq_client import conn

class NoOpDeathPenalty(BaseDeathPenalty):
    def setup_death_penalty(self):
        pass

    def cancel_death_penalty(self):  # ✅ add this
        pass

    def cancel(self):
        pass

class WindowsWorker(SimpleWorker):
    death_penalty_class = NoOpDeathPenalty  # ✅ point to the no-op class

worker = WindowsWorker(["default"], connection=conn)
worker.work()