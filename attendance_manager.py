"""
attendance_manager.py
Handles saving attendance to attendance.csv, preventing duplicates, and computing dashboard stats.
"""

import json
import os
import time
from datetime import datetime
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ATTENDANCE_CSV = os.path.join(BASE_DIR, "attendance", "attendance.csv")
DEFAULT_UNKNOWN_JSON = os.path.join(BASE_DIR, "attendance", "unknown_events.json")

COLUMNS = ["Student ID", "Student Name", "Date", "Check-in Time", "Attendance Status"]
STATUS_PRESENT = "Present"
STATUS_NOT_MARKED = "Not Marked"


class AttendanceManager:
    def __init__(self, csv_path=DEFAULT_ATTENDANCE_CSV, unknown_path=DEFAULT_UNKNOWN_JSON):
        self.csv_path = csv_path
        self.unknown_path = unknown_path
        self.last_unknown_time = 0

        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            pd.DataFrame(columns=COLUMNS).to_csv(self.csv_path, index=False)

        if not os.path.exists(self.unknown_path):
            with open(self.unknown_path, "w", encoding="utf-8") as f:
                json.dump({"events": []}, f, indent=2)

    def get_records(self):
        """Read attendance.csv as a pandas DataFrame."""
        if not os.path.exists(self.csv_path):
            return pd.DataFrame(columns=COLUMNS)
        try:
            df = pd.read_csv(self.csv_path, dtype=str).fillna("")
            for col in COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return df[COLUMNS]
        except Exception:
            return pd.DataFrame(columns=COLUMNS)

    def mark_attendance(self, student_id, student_name):
        """
        Mark a recognized student as Present once per day.
        Never marks attendance for an Unknown Person.
        Returns a dictionary with status and message.
        """
        if not student_id or not student_name or student_name == "Unknown Person":
            return {
                "marked": False,
                "already_marked": False,
                "status": STATUS_NOT_MARKED,
                "message": "Unknown Person detected. Attendance not marked.",
            }

        now = datetime.now()
        today = now.strftime("%Y-%m-%d")
        check_in_time = now.strftime("%H:%M:%S")

        df = self.get_records()
        already = df[
            (df["Student ID"] == str(student_id))
            & (df["Date"] == today)
            & (df["Attendance Status"] == STATUS_PRESENT)
        ]

        if not already.empty:
            prior_time = already.iloc[0]["Check-in Time"]
            return {
                "marked": False,
                "already_marked": True,
                "status": STATUS_PRESENT,
                "message": f"Already marked Present today at {prior_time}.",
            }

        new_row = pd.DataFrame([{
            "Student ID": str(student_id),
            "Student Name": str(student_name),
            "Date": today,
            "Check-in Time": check_in_time,
            "Attendance Status": STATUS_PRESENT,
        }])

        updated_df = pd.concat([df, new_row], ignore_index=True)
        updated_df.to_csv(self.csv_path, index=False)

        return {
            "marked": True,
            "already_marked": False,
            "status": STATUS_PRESENT,
            "message": f"Attendance marked Present for {student_name} at {check_in_time}.",
        }

    def record_unknown_person(self, cooldown_seconds=8):
        """Count an unknown person detection with cooldown so one person isn't counted every frame."""
        now_sec = time.time()
        if (now_sec - self.last_unknown_time) < cooldown_seconds:
            return False

        self.last_unknown_time = now_sec
        try:
            with open(self.unknown_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {"events": []}

        now = datetime.now()
        data.setdefault("events", []).append({
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
        })

        with open(self.unknown_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return True

    def get_unknown_count(self, target_date=None):
        """Return total unknown person sightings (optionally filtered by date)."""
        try:
            with open(self.unknown_path, "r", encoding="utf-8") as f:
                events = json.load(f).get("events", [])
        except Exception:
            events = []

        if target_date is None:
            return len(events)
        return sum(1 for ev in events if ev.get("date") == target_date)

    def get_daily_summary(self, students, target_date):
        """Show both Present and Not Marked registered students for a given date."""
        df = self.get_records()
        day_df = df[(df["Date"] == target_date) & (df["Attendance Status"] == STATUS_PRESENT)]

        present_times = {}
        for _, row in day_df.iterrows():
            present_times[row["Student ID"]] = row["Check-in Time"]

        rows = []
        for s in students:
            sid = s["student_id"]
            if sid in present_times:
                rows.append({
                    "Student ID": sid,
                    "Student Name": s["name"],
                    "Date": target_date,
                    "Check-in Time": present_times[sid],
                    "Attendance Status": STATUS_PRESENT,
                })
            else:
                rows.append({
                    "Student ID": sid,
                    "Student Name": s["name"],
                    "Date": target_date,
                    "Check-in Time": "-",
                    "Attendance Status": STATUS_NOT_MARKED,
                })

        return pd.DataFrame(rows, columns=COLUMNS)

    def filter_records(self, search_text="", target_date=None, status="All", students=None, show_not_marked=False):
        """Filter attendance records by name/ID, date, and status."""
        if show_not_marked and target_date and students is not None:
            df = self.get_daily_summary(students, target_date)
        else:
            df = self.get_records()
            if target_date:
                df = df[df["Date"] == target_date]

        if status != "All":
            df = df[df["Attendance Status"] == status]

        query = search_text.strip().lower()
        if query:
            df = df[
                df["Student ID"].str.lower().str.contains(query, na=False)
                | df["Student Name"].str.lower().str.contains(query, na=False)
            ]

        if not df.empty:
            df = df.sort_values(by=["Date", "Check-in Time"], ascending=[False, False]).reset_index(drop=True)
        return df

    def get_stats(self, total_registered, target_date=None):
        """Return summary statistics for the Dashboard page."""
        if target_date is None:
            target_date = datetime.now().strftime("%Y-%m-%d")

        df = self.get_records()
        day_present = df[(df["Date"] == target_date) & (df["Attendance Status"] == STATUS_PRESENT)]
        present_count = int(day_present["Student ID"].nunique()) if not day_present.empty else 0
        not_marked_count = max(0, total_registered - present_count)
        percentage = round((present_count / total_registered * 100.0), 1) if total_registered > 0 else 0.0

        recent = df.sort_values(by=["Date", "Check-in Time"], ascending=[False, False]).head(10).reset_index(drop=True)

        return {
            "date": target_date,
            "total_registered": total_registered,
            "total_present": present_count,
            "total_not_marked": not_marked_count,
            "total_unknown": self.get_unknown_count(target_date),
            "attendance_percentage": percentage,
            "recent_records": recent,
            "all_records": df,
        }
