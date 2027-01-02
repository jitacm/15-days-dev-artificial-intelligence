"""Validate relational inputs and compile the session catalogue."""

from pathlib import Path

import pandas as pd

from generate_data import SCHEMA
from .chromosome import Session, Gene


class College:
    def __init__(self, folder=Path(__file__).resolve().parents[1] / "data"):
        self.tables = {}

        for name, fields in SCHEMA.items():
            df = pd.read_csv(folder / (name + ".csv"))

            if (
                df.empty
                or set(fields.split()) - set(df)
                or df.isna().any().any()
                or df.duplicated(
                    fields.split()[:2 if name == "availability" else 1]
                ).any()
            ):
                raise ValueError(f"Check columns, IDs and blanks in {name}")

            self.tables[name] = df

        def lookup(name):
            df = self.tables[name]
            return {r[0]: r for r in df.itertuples(index=False)}

        self.faculty = lookup("faculty")
        self.rooms = lookup("rooms")
        self.slots = lookup("timeslots")
        self.subjects = lookup("subjects")
        self.divisions = lookup("divisions")

        availability = self.tables["availability"]

        if (
            set(self.slots) != set(range(30))
            or not availability.available.isin([0, 1]).all()
        ):
            raise ValueError("Check slot IDs and availability")

        self.free = {
            (r.faculty_id, r.slot_id)
            for r in availability.itertuples()
            if r.available
        }

        if not set(availability.faculty_id).issubset(self.faculty):
            raise ValueError("Availability contains unknown faculty IDs")

        if not set(availability.slot_id).issubset(self.slots):
            raise ValueError("Availability contains unknown slot IDs")

        self.events = {}
        self.options = {}

        for a in self.tables["teaching_assignments"].itertuples():

            if a.faculty_id not in self.faculty:
                raise ValueError(f"Unknown faculty ID: {a.faculty_id}")

            if a.subject_id not in self.subjects:
                raise ValueError(f"Unknown subject ID: {a.subject_id}")

            if a.division_id not in self.divisions:
                raise ValueError(f"Unknown division ID: {a.division_id}")

            s = self.subjects[a.subject_id]
            d = self.divisions[a.division_id]

            if (
                self.faculty[a.faculty_id].department != s.department
                or d.department != s.department
                or s.sessions_per_week < 1
                or s.duration_periods not in (1, 2, 3)
                or d.student_count < 1
            ):
                raise ValueError(f"Invalid allocation {a.assignment_id}")

            event = Session(
                a.faculty_id,
                a.division_id,
                a.subject_id,
                s.subject_type,
                s.duration_periods,
                d.student_count,
            )

            options = [
                Gene(t, r)
                for t in self.slots
                for r in self.rooms
                if not self.errors(event, Gene(t, r))
            ]

            if not options:
                raise ValueError(f"No valid room or time for {s.subject_name}")

            for i in range(s.sessions_per_week):
                key = f"{a.assignment_id}-{i}"
                self.events[key] = event
                self.options[key] = options

    def errors(self, e, g):
        errors = []

        if g.room not in self.rooms:
            return ["Unknown room"]

        if g.slot not in self.slots:
            return ["Unknown slot"]

        room = self.rooms[g.room]

        if room.capacity < e.size:
            errors.append("Capacity")

        if room.room_type != e.kind:
            errors.append("Room type")

        for t in range(g.slot, g.slot + e.duration):
            if t not in self.slots or (
                t > g.slot
                and (
                    self.slots[t].weekday != self.slots[t - 1].weekday
                    or self.slots[t].start_time != self.slots[t - 1].end_time
                )
            ):
                errors.append("Break or boundary")
                break

            if (e.faculty, t) not in self.free:
                errors.append("Unavailable")

        return errors
