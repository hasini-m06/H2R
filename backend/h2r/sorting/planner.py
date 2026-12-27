from enum import StrEnum

class SortState(StrEnum):
    IDLE="IDLE"; SCAN="SCAN"; CLASSIFY="CLASSIFY"; PLAN="PLAN"; CHECK_REACHABILITY="CHECK_REACHABILITY"
    APPROACH="APPROACH"; DESCEND="DESCEND"; GRASP="GRASP"; LIFT="LIFT"; TRANSFER="TRANSFER"
    RELEASE="RELEASE"; RETREAT="RETREAT"; VERIFY="VERIFY"; COMPLETE="COMPLETE"
    PAUSED="PAUSED"; CANCELLED="CANCELLED"; FAULT="FAULT"; RETRY="RETRY"

class SortPlan:
    def __init__(self): self.state=SortState.IDLE; self.preview=None; self.confirmed=False
    def inspect(self, cube, destination, *, table_calibrated: bool, frame_fresh: bool,
                tracking_normal: bool, estopped: bool) -> dict:
        """Build a read-only surface-to-region preview; never marks hardware ready."""
        reasons=[]
        start=(cube.get('table_position_m') if cube is not None and table_calibrated and frame_fresh else None)
        target=(destination.get('table_position_m') if destination is not None and table_calibrated and frame_fresh else None)
        if cube is None: reasons.append('Selected cube is not present in the latest perception frame.')
        elif start is None: reasons.append('Cube table-frame position is unavailable.')
        if destination is None: reasons.append('Destination bin has not been identified and localized from depth.')
        elif target is None: reasons.append('Destination bin table-frame position is unavailable.')
        if not table_calibrated: reasons.append('Table-frame calibration is missing, stale, low-confidence, or ARKit tracking is not Normal.')
        if not frame_fresh: reasons.append('Latest iPhone RGB-D frame is missing or older than 2 seconds.')
        if cube is not None and float(cube.get('confidence') or 0)<0.8:
            reasons.append('Cube colour/shape confidence is below the existing 0.8 planner gate.')
        if destination is not None and float(destination.get('confidence') or 0)<0.6:
            reasons.append('Bin depth localization confidence is below 0.6.')
        if not tracking_normal: reasons.append('ARKit tracking is not Normal.')
        if estopped: reasons.append('Software E-stop is latched.')
        distance=None
        if start is not None and target is not None and table_calibrated and frame_fresh:
            distance=float(sum((float(start[a])-float(target[a]))**2 for a in ('x','y','z'))**0.5)
        reasons.append('Robot reachability is unavailable: physical robot geometry is not commissioned.')
        complete=start is not None and target is not None and table_calibrated and frame_fresh
        return {'state':'PREVIEW_ONLY' if complete else 'INCOMPLETE','actuation_enabled':False,
            'ready_for_execution':False,'cube_id':None if cube is None else cube.get('id'),
            'destination_bin_id':None if destination is None else destination.get('id'),
            'assignment':None if cube is None or destination is None else {
                'cube_colour':cube.get('colour'),'bin_colour':destination.get('colour')},
            'start_table_m':start,'start_kind':'observed_cube_surface_region_median' if start is not None else None,
            'target_table_m':target,'target_kind':'observed_bin_surface_region_median' if target is not None else None,
            'distance_m':distance,'coordinate_frame':'operator_table' if table_calibrated else None,
            'cube_confidence':None if cube is None else cube.get('confidence'),
            'bin_confidence':None if destination is None else destination.get('confidence'),
            'rejection_reasons':reasons}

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
