from enum import StrEnum

class SortState(StrEnum):
    IDLE="IDLE"; SCAN="SCAN"; CLASSIFY="CLASSIFY"; PLAN="PLAN"; CHECK_REACHABILITY="CHECK_REACHABILITY"
    APPROACH="APPROACH"; DESCEND="DESCEND"; GRASP="GRASP"; LIFT="LIFT"; TRANSFER="TRANSFER"
    RELEASE="RELEASE"; RETREAT="RETREAT"; VERIFY="VERIFY"; COMPLETE="COMPLETE"
    PAUSED="PAUSED"; CANCELLED="CANCELLED"; FAULT="FAULT"; RETRY="RETRY"

class SortPlan:
    def __init__(self): self.state=SortState.IDLE; self.preview=None; self.confirmed=False
    def prepare(self, target, destination, camera_calibrated, robot_calibrated, safe, reachable):
        if not all((camera_calibrated,robot_calibrated,safe,reachable)) or target.get("confidence",0)<.8 or destination is None:
            self.state=SortState.FAULT
            raise ValueError("sort preconditions failed")
        self.preview={"target":target,"destination":destination,"sequence":["APPROACH","DESCEND","GRASP","LIFT","TRANSFER","RELEASE","RETREAT","VERIFY"]}
        self.state=SortState.PLAN
        return self.preview
    def confirm(self):
        if self.preview is None: raise RuntimeError("no plan preview")
        self.confirmed=True
