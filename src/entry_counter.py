import time


class EntryExitCounter:

    def __init__(self, roi, margin=20):

        self.roi = roi
        self.margin = margin

        self.person_states = {}
        self.last_seen = {}

        self.entry_count = 0
        self.exit_count = 0

    def get_region(self, point):

        # Reuse your previous get_region logic
        pass

    def update(self, track_id, point):

        # Determine current region
        # Retrieve previous state
        # Detect state transition
        # Update counters
        # Return event
        pass