"""Writes the Grafana dashboard "SkyBot Tests" (docker/monitor/grafana/provisioning/dashboards/skybot_tests.json) for the
campaign board (tools/campaign_board.py -> tools/campaign_history_merge.py -> /data/campaign_history.db; ASS-013 section 20).
Generated, not hand-edited: change this file and run it.

    python tools/campaign_board_dashboard.py

Rules the owner set (2026-11-04), and where each is kept:
  only true tasks          every panel reads the history DB the driver's own records fill; the calendar's future windows are
                           laid out from the driver's order and estimates by the merge (ASS-013 section 20.2), never by hand.
  no calendar overlap      the campaign's runs are serial (tools/campaign_board.py enforces and flags it); the calendar draws them
                           as is. Slurm jobs run side by side, and are drawn so (2026-12-24).
  unavailable = empty      AVAILABLE (below) is true only while the driver reported the campaign live AND the last update is
                           under 15 minutes old (Grafana's own clock). Otherwise "running now" and the calendar's running and
                           planned campaign tasks are empty (what finished stays, and so do the Slurm jobs) and a banner says why; the counts and queue time stay at their last known values.
  readable                 plain descriptions; durations as text (36 s, 2 h 30 min), never 0.0100.
  Start / Pause / Stop     three buttons (Business Forms panel 5.1.0) that POST to scripts/campaign_control.py on main, which runs
                           the campaign's own campaign_ctl.sh. Each asks for confirmation. The control address and token are
                           PLACEHOLDERS here (__CONTROL_URL__, __CONTROL_TOKEN__); scripts/campaign_board_deploy.sh fills them
                           from observer/control.env on main when it copies the dashboard to the monitor host, so the token is
                           never in this repository.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docker/monitor/grafana/provisioning/dashboards/skybot_tests.json")
DS = {"type": "frser-sqlite-datasource", "uid": "campaign-board"}
STALE_S = 900
AVAILABLE = (f"(SELECT system_state IN ('available', 'pausing') AND (CAST(strftime('%s','now') AS INTEGER) - CAST(strftime('%s', generated) AS INTEGER)) "
             f"< {STALE_S} FROM meta)")
OUTCOME_COLORS = {"done": "green", "failed": "red", "running": "blue", "stopped by owner": "orange", "host went down": "purple",
                  "no end recorded": "#8f8f8f", "planned": "#C4A000", "cancelled": "orange", "paused": "light-blue"}
# Slurm's states in the calendar's words; anything else that ended (TIMEOUT, OUT_OF_MEMORY, NODE_FAIL, ...) failed
SLURM_OUTCOME = ("CASE state WHEN 'COMPLETED' THEN 'done' WHEN 'RUNNING' THEN 'running' WHEN 'COMPLETING' THEN 'running' WHEN 'CONFIGURING' THEN 'running' WHEN 'RESIZING' THEN 'running' "
                 "WHEN 'SIGNALING' THEN 'running' WHEN 'STAGE_OUT' THEN 'running' WHEN 'STOPPED' THEN 'paused' WHEN 'SUSPENDED' THEN 'paused' "
                 "WHEN 'CANCELLED' THEN 'cancelled' WHEN 'ENDED (not seen)' THEN 'no end recorded' ELSE 'failed' END")
CAL_MIN = 5                                            # minutes; shorter Slurm jobs are only in the jobs table
_id = [0]


def q(sql, times=()):
    return {"datasource": DS, "refId": "A", "queryType": "table", "queryText": sql, "rawQueryText": sql, "timeColumns": list(times)}


def panel(kind, title, sql, x, y, w, h, times=(), desc="", **extra):
    _id[0] += 1
    p = {"id": _id[0], "type": kind, "title": title, "description": desc, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "targets": [q(sql, times)]}
    p.update(extra)
    return p


def stat(title, sql, x, y, w, h=4, unit="none", desc="", steps=None, mappings=None, size=None):
    opts = {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "/.*/", "values": False}, "colorMode": "background", "graphMode": "none",
            "textMode": "value", "justifyMode": "center", "wideLayout": True}
    if size:
        opts["text"] = {"valueSize": size}
    return panel("stat", title, sql, x, y, w, h, (), desc, options=opts,
                 fieldConfig={"defaults": {"unit": unit, "decimals": 0, "mappings": mappings or [],
                                           "thresholds": {"mode": "absolute", "steps": steps or [{"color": "blue", "value": None}]},
                                           "color": {"mode": "thresholds"}}, "overrides": []})


def table(title, sql, x, y, w, h, times=(), desc="", overrides=None):
    return panel("table", title, sql, x, y, w, h, times, desc,
                 options={"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
                 fieldConfig={"defaults": {"custom": {"align": "auto", "inspect": True, "cellOptions": {"type": "auto", "wrapText": False}}},
                              "overrides": overrides or []})


LINK = [{"title": "Show this task", "url": "/d/skybot-tests/skybot-tests?var-stage=${__value.raw}&${__url_time_range}"}]


def link(col, width=None):
    props = [{"id": "links", "value": LINK}]
    if width:
        props.append({"id": "custom.width", "value": width})
    return {"matcher": {"id": "byName", "options": col}, "properties": props}


def width(col, w):
    return {"matcher": {"id": "byName", "options": col}, "properties": [{"id": "custom.width", "value": w}]}


def colored(col, mapping, mode="color-text"):
    return {"matcher": {"id": "byName", "options": col}, "properties": [
        {"id": "custom.cellOptions", "value": {"type": mode}},
        {"id": "mappings", "value": [{"type": "value", "options": {k: {"color": v, "index": i} for i, (k, v) in enumerate(mapping.items())}}]}]}


CONTROL_URL = "__CONTROL_URL__"
CONTROL_TOKEN = "__CONTROL_TOKEN__"
NOTIFY = """const r = context.panel.response;
if (r && r.ok) {
  context.grafana.notifySuccess(['Campaign', '%s']);
} else if (r) {
  r.json().then((j) => context.grafana.notifyError(['Campaign', j.error || ('HTTP ' + r.status)]))
    .catch(() => context.grafana.notifyError(['Campaign', 'HTTP ' + r.status]));
} else {
  context.grafana.notifyError(['Campaign', 'The control service on main did not answer. Nothing was changed.']);
}"""
BUTTONS = [
    # action, label, colour (the dashboard's own green / orange / red), icon, confirmation title, body, success text
    ("start", "Start", "#73BF69", "play", "Start the campaign?",
     "The campaign service starts (or a pending pause is cancelled) and the driver runs the next task in its queue. "
     "An interrupted task repeats its current seed.", "Start sent. The board updates within a minute."),
    ("pause", "Pause", "#FF9830", "pause", "Pause after the running task?",
     "The task that is running now FINISHES normally; then nothing new starts. Nothing is lost. Press Start to resume.",
     "Pause sent. The running task finishes, then the campaign holds."),
    ("stop", "Stop now", "#F2495C", "square-shape", "Stop the campaign NOW?",
     "The running task is interrupted at once and the campaign service stops. The interrupted seed's progress is lost and "
     "repeats on Start; finished seeds are kept. Use Pause to let the task finish instead.",
     "Stop sent. The running task ends now; its seed repeats on Start."),
]


def control(action, label, color, icon, title, body, done, x, y, w, h):
    _id[0] += 1
    return {"id": _id[0], "type": "volkovlabs-form-panel", "title": "", "transparent": True, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "description": body, "datasource": DS, "targets": [],
            "options": {
                "layout": {"variant": "none", "padding": 0, "sections": []},
                "buttonGroup": {"orientation": "center", "size": "lg"},
                "submit": {"variant": "custom", "backgroundColor": color, "foregroundColor": "#FFFFFF", "icon": icon, "text": label},
                "reset": {"variant": "hidden", "text": "Reset", "icon": "process", "backgroundColor": "purple", "foregroundColor": "yellow"},
                "saveDefault": {"variant": "hidden", "text": "Save default", "icon": "save"},
                "initial": {"method": "-", "code": "", "contentType": "application/json", "highlight": False, "highlightColor": "red"},
                "update": {"method": "POST", "url": f"{CONTROL_URL}/control/{action}", "header": [{"name": "X-Campaign-Token", "value": CONTROL_TOKEN}],
                           "contentType": "application/json", "payloadMode": "all", "confirm": True, "code": NOTIFY % done},
                "updateEnabled": "auto",
                "confirmModal": {"title": title, "body": body, "confirm": f"Yes, {label.lower()}", "cancel": "Cancel",
                                 "columns": {"include": [], "name": "Label", "oldValue": "Old Value", "newValue": "New Value"},
                                 "elementDisplayMode": "modified"},
                "elements": [], "sync": False}}


def text_element(eid, title, tooltip, width=60):
    return {"uid": f"el-{eid}", "id": eid, "title": title, "type": "string", "value": "", "section": "", "labelWidth": 14, "width": width,
            "tooltip": tooltip, "unit": "", "hidden": False, "disabled": False, "showIf": ""}


def register_form(action, label, color, icon, title, body, done, elements, x, y, w, h):
    """ASS-013 section 39: retire / restore a task in the owner's register (scripts/campaign_control.py, tools/campaign_retire.py)."""
    p = control(action, label, color, icon, title, body, done, x, y, w, h)
    p["title"], p["transparent"] = title.rstrip("?"), False
    p["options"]["elements"] = elements
    p["options"]["layout"] = {"variant": "single", "padding": 10, "sections": []}
    p["options"]["confirmModal"]["elementDisplayMode"] = "all"
    return p


def build():
    P = []
    green_red = [{"type": "value", "options": {"AVAILABLE": {"color": "green", "index": 0}, "UNAVAILABLE": {"color": "red", "index": 1},
                                               "PAUSING": {"color": "orange", "index": 2}}}]
    P.append(stat("System", f"SELECT CASE WHEN {AVAILABLE} THEN (CASE WHEN system_state = 'pausing' THEN 'PAUSING' ELSE 'AVAILABLE' END) "
                  "ELSE 'UNAVAILABLE' END AS system FROM meta", 0, 0, 4,
                  desc="AVAILABLE while the campaign driver on main reports itself live and its last update is under 15 minutes old.",
                  mappings=green_red))
    P.append(stat("Running now", f"SELECT CASE WHEN {AVAILABLE} THEN running || CASE WHEN running_elapsed != '' THEN ' (' || running_elapsed || ' so far)' "
                  "ELSE '' END ELSE 'unknown: system unavailable' END AS running FROM meta", 4, 0, 7, size=22,
                  desc="Shown only when the driver's state, a live process and an active campaign service all agree."))
    P.append(stat("Tasks in the queue", "SELECT queued_stages AS tasks FROM meta", 11, 0, 3, desc="Tasks the driver will run, after the running one, without anyone's help."))
    P.append(stat("Queue time", "SELECT queued_text AS queue_time FROM meta", 14, 0, 3, size=26,
                  desc="The sum of the driver's own estimates for the queued tasks. Not a prediction of when they start."))
    P.append(stat("Wait for a person", "SELECT waiting_person_stages AS tasks FROM meta", 17, 0, 2,
                  steps=[{"color": "green", "value": None}, {"color": "purple", "value": 1}]))
    P.append(stat("Blocked", "SELECT blocked_stages AS tasks FROM meta", 19, 0, 2, steps=[{"color": "green", "value": None}, {"color": "orange", "value": 1}],
                  desc="Will not run until a failed or held task they depend on is fixed."))
    P.append(stat("Crashes (24 h)", "SELECT crashes_24h AS crashes FROM meta", 21, 0, 3, steps=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
                  desc="Failed tasks, host shutdowns, out-of-memory kills, reaped processes, failed wave jobs. Owner stops are not crashes."))
    P.append(stat("Status", f"SELECT CASE WHEN {AVAILABLE} AND system_state = 'pausing' THEN 'PAUSING: ' || unavailable_reason || "
                  f"' (as of ' || generated || ' UTC).' WHEN {AVAILABLE} THEN 'Live: everything below comes from the campaign driver on main, updated every 5 minutes "
                  "(last update ' || generated || ' UTC).' WHEN system_state NOT IN ('available', 'pausing') THEN 'SYSTEM UNAVAILABLE: ' || unavailable_reason || "
                  "' (as of ' || generated || ' UTC). Counts and queue time are the last known values; the calendar shows Slurm jobs and finished campaign tasks.' "
                  "ELSE 'SYSTEM UNAVAILABLE: no update from main since ' || generated || ' UTC. Counts and queue time are the last known values; "
                  "the calendar shows Slurm jobs and finished campaign tasks.' END AS status FROM meta", 0, 4, 24, 2, size=14,
                  steps=[{"color": "transparent", "value": None}]))
    cal_sql = ("SELECT title AS task, start, COALESCE(\"end\", strftime('%Y-%m-%dT%H:%M:%SZ','now')) AS \"end\", outcome, category, "
               f"details FROM calendar WHERE '$system' = 'main' AND {AVAILABLE} "
               "UNION ALL SELECT title, start, \"end\", outcome, category, "
               f"details FROM calendar_done WHERE '$system' = 'main' AND COALESCE({AVAILABLE}, 0) = 0 "
               f"UNION ALL SELECT name || ' (' || jobid || ')', start, COALESCE(\"end\", last_seen), {SLURM_OUTCOME}, 'Slurm', "
               "'Slurm job ' || jobid || ': ' || state || ', ran ' || COALESCE(elapsed, '?') || ', ' || cpus || ' CPUs, memory ' || COALESCE(mem, '?') "
               "|| COALESCE(', ' || gres, '') FROM slurm_jobs WHERE node = '$system' AND start > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-180 days') "
               "AND state NOT IN ('PENDING', 'REQUEUED') "        # it waits again; the start it kept is that of its last try
               f"AND (state IN ('RUNNING', 'SUSPENDED') OR strftime('%s', COALESCE(\"end\", last_seen)) - strftime('%s', start) >= {CAL_MIN * 60}) ORDER BY start")
    cal = panel("marcusolsson-calendar-panel", "Calendar of $system: what ran and what runs now (click one)", cal_sql, 0, 6, 24, 18, ["start", "end"],
                "Pick the machine in the System menu. Slurm jobs of 5 minutes or longer, side by side when they ran together: green done, red "
                "failed, orange cancelled, blue running, light blue paused by gaming mode, grey no end recorded; the jobs table has every one, and "
                "waiting jobs have no time yet, so they are in the waiting list. On main also the test campaign's tasks. "
                "Past: real runs from the driver's own log (green done, red failed, orange stopped by the owner, purple ended by a host "
                "shutdown). Now: the running task in blue over its allotted window. Future, in gold: every task the driver will run by "
                "itself, in its order, each allotted exactly the driver's estimate, back to back; rebuilt every 5 minutes from the "
                "driver, so the windows shift as tasks finish early or late. A window is a plan, never a time limit: a task that "
                "runs long keeps running and the later windows move back. Tasks waiting for a person or blocked are not placed. Tasks that ran back to back within 15 minutes are one block (the details list each), so nothing overlaps. "
                "While the campaign is not running, its running and planned tasks are left out. Times in your browser's time zone.",
                options={"textField": "task", "descriptionField": "details", "timeField": "start", "endTimeField": "end", "colorField": "outcome",
                         "colors": "thresholds", "labelFields": ["category"], "views": ["day", "week", "month"], "defaultView": "week",
                         "showEventTooltip": True, "displayFields": ["description", "labels", "time", "text"], "quickLinks": False,
                         "timeRangeType": "default"},
                fieldConfig={"defaults": {}, "overrides": [{"matcher": {"id": "byName", "options": "outcome"}, "properties": [
                    {"id": "mappings", "value": [{"type": "value", "options": {k: {"color": v, "index": i} for i, (k, v) in enumerate(OUTCOME_COLORS.items())}}]},
                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "#8f8f8f"}}]}]})
    P.append(cal)
    status_colors = {"running": "blue", "runnable": "green", "queued": "text", "blocked": "orange", "failed": "red", "waits for a person": "purple", "done": "green"}
    P.append(table("Queue: what the driver will run next, in its order (click a task)",
                   "SELECT priority, id AS task, description AS what_it_does, category, status, est_text AS estimate, why AS waiting_for "
                   "FROM stages WHERE priority IS NOT NULL ORDER BY priority", 0, 24, 24, 11, (),
                   "Priority 0 is running, 1 runs next. Order and estimates are the driver's own. Last known values while the system is unavailable.",
                   [link("task", 260), width("priority", 70), width("estimate", 100), width("status", 110), colored("status", status_colors)]))
    detail_rows = [("Task", "id"), ("Priority (0 = running, 1 = next)", "COALESCE(priority, 'not in the queue')"), ("Status", "status"),
                   ("What it does", "description"), ("Category", "category"), ("Kind of task", "type"), ("Driver's technical title", "technical_title"),
                   ("Driver's estimate", "est_text"), ("Running for", "elapsed_text"), ("System", "system"), ("Waiting for", "why"),
                   ("Requires", "requires"), ("Last started (UTC)", "last_started"), ("Last ended (UTC)", "last_ended"), ("Return code", "rc"),
                   ("Attempts", "attempts"), ("Folder on main", "folder")]
    sq = lambda t: t.replace("'", "''")                # labels like "Driver's estimate" inside SQL strings
    detail = " UNION ALL ".join(f"SELECT '{sq(k)}' AS field, CAST({v} AS TEXT) AS value FROM stages WHERE id = '$stage'" for k, v in detail_rows)
    P.append(table("Task: $stage", detail, 0, 35, 12, 14, (), "Pick a task in the menu at the top, or click one in a table.", [width("field", 190)]))
    P.append(table("Runs of $stage", "SELECT start, \"end\", outcome, duration_text AS duration, detail FROM runs WHERE stage = '$stage' ORDER BY start DESC",
                   12, 35, 12, 14, ["start", "end"], "Every time this task ran, from the driver's log.", [colored("outcome", OUTCOME_COLORS)]))
    P.append(table("History: every run, newest first (kept permanently on the monitor host)",
                   "SELECT start, \"end\", stage AS task, outcome, duration_text AS duration, category, description AS what_it_does FROM runs ORDER BY start DESC",
                   0, 49, 24, 12, ["start", "end"], "Never deleted, so past tasks stay viewable after the driver prunes its log.",
                   [link("task", 260), colored("outcome", OUTCOME_COLORS), width("duration", 100)]))
    P.append(table("Crashes and other events", "SELECT ts AS time, severity, kind, stage AS task, detail FROM crashes ORDER BY ts DESC LIMIT 500",
                   0, 61, 12, 11, ["time"], "crash: failed task, host shutdown, out of memory, reaped process, failed wave job. info: owner stops, pauses, "
                   "retries, recoveries.", [colored("severity", {"crash": "red", "info": "transparent"}, "color-background"), width("severity", 80), link("task")]))
    P.append(table("Wait for a person, or blocked", "SELECT id AS task, status, est_text AS estimate, why AS waiting_for FROM stages "
                   "WHERE status IN ('blocked', 'waits for a person') ORDER BY status, plan_order", 12, 61, 12, 11, (), "",
                   [link("task", 260), colored("status", status_colors)]))
    P.append(table("Driver's estimates against what happened (finished runs)",
                   "SELECT r.stage AS task, s.est_text AS estimate, r.duration_text AS actual, ROUND(r.hours / NULLIF(s.est_hours, 0), 2) AS actual_over_estimate, "
                   "r.outcome FROM runs r JOIN stages s ON s.id = r.stage WHERE r.outcome IN ('done', 'failed') ORDER BY r.start DESC LIMIT 200",
                   0, 72, 12, 10, (), "The estimate is the driver's own number. Values near 1 mean it was right.",
                   [link("task", 260), colored("outcome", OUTCOME_COLORS)]))
    P.append(table("Where this data comes from", "SELECT 'Driver' AS item, source_driver AS value FROM meta UNION ALL SELECT 'Driver campaign.py (sha256)', "
                   "source_driver_sha FROM meta UNION ALL SELECT 'State file (sha256)', source_state_sha FROM meta UNION ALL SELECT 'Driver log lines read', "
                   "CAST(source_log_lines AS TEXT) FROM meta UNION ALL SELECT 'Runs found', CAST(source_runs AS TEXT) FROM meta UNION ALL "
                   "SELECT 'Snapshot taken (UTC)', generated FROM meta UNION ALL SELECT 'Runs in the permanent history', CAST(COUNT(*) AS TEXT) FROM runs",
                   12, 72, 12, 10, (), "Every snapshot names the driver and the hashes of the files it read.", [width("item", 230)]))
    # the controls row sits under the status line; everything from the calendar down moves 3 rows
    for p in P:
        if p["gridPos"]["y"] >= 6:
            p["gridPos"]["y"] += 3
    for i, b in enumerate(BUTTONS):
        P.append(control(*b, x=4 * i, y=6, w=4, h=3))
    # the owner's retire register (ASS-013 section 39), below everything else: denied tasks leave the queue, the tables above and
    # every counter; the driver never starts them; nothing is deleted and Restore brings a task back
    low = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in P)
    P.append(register_form(
        "retire", "Retire", "#8F3BB8", "trash-alt", "Retire a task?",
        "The task leaves the queue, the tables above and every counter, and the driver will never start it; tasks that can only "
        "follow it go with it. Nothing is deleted: its records stay and Restore brings it back. A running task cannot be retired.",
        "Retired. The board updates within a minute.",
        [text_element("stage", "Task", "A task id, or a prefix ending in * to retire a whole family (for example cat_*)."),
         text_element("reason", "Reason", "Why it is no longer relevant (kept in the register and the campaign log).", 100)],
        0, low, 12, 8))
    P.append(register_form(
        "restore", "Restore", "#5794F2", "history", "Restore a retired task?",
        "Takes the pattern out of the register: the task returns to the board as the driver classifies it, and can run again.",
        "Restored. The board updates within a minute.",
        [text_element("stage", "Pattern", "Exactly as it appears in the Retired tasks table's pattern column.")],
        12, low, 12, 8))
    P.append(table("Retired tasks", "SELECT id AS task, why AS reason, driver_status AS driver_record, est_text AS estimate, "
                   "category FROM stages WHERE status = 'retired' ORDER BY plan_order", 0, low + 8, 24, 10, (),
                   "Tasks the owner retired (and tasks that can only follow one). Not counted anywhere above; the driver never starts them.",
                   [link("task", 260)]))
    P.append(stat("Retired", "SELECT retired_stages AS tasks FROM meta", 0, low + 18, 4, 3,
                  desc="Tasks in the owner's retire register, with the tasks that can only follow them. Not in any other counter."))
    # OPS-012 section 7 (owner 2026-11-21: "show main's jobs as well as the jobs of any other skybot, node1, node2 job through a
    # button like in node exporter that allows me to switch which system I am viewing"): a System menu and a section below the
    # controls; everything from y = 9 down moves SYS_H rows
    SYS_H = 14
    for p in P:
        if p["gridPos"]["y"] >= 9:
            p["gridPos"]["y"] += SYS_H
    y0 = 9
    node = "FROM slurm_nodes WHERE node = '$system'"
    P.append(stat("$system in Slurm", f"SELECT COALESCE((SELECT state {node}), 'not in Slurm') AS state", 0, y0, 4,
                  desc="The machine's Slurm state (idle, mixed, allocated, drained, down). main shows 'not in Slurm' until it joins "
                       "(OPS-012 section 5).",
                  mappings=[{"type": "value", "options": {"idle": {"color": "green", "index": 0}, "mixed": {"color": "blue", "index": 1},
                                                          "allocated": {"color": "blue", "index": 2}, "not in Slurm": {"color": "text", "index": 3}}}]))
    P.append(stat("CPUs in use", f"SELECT cpus_alloc || ' / ' || cpus AS cpus {node}", 4, y0, 4, size=26,
                  desc="CPUs Slurm has given to jobs on this machine, of its total."))
    P.append(stat("Free memory", f"SELECT free_mem_mb AS mb {node}", 8, y0, 4, unit="decmbytes",
                  desc="Memory free on the machine as Slurm last read it (everything on it, not only Slurm jobs)."))
    P.append(stat("Slurm jobs running here", "SELECT COALESCE(SUM(state = 'RUNNING'), 0) || CASE WHEN SUM(state = 'SUSPENDED') > 0 "
                  "THEN ' + ' || SUM(state = 'SUSPENDED') || ' paused' ELSE '' END AS jobs FROM slurm_jobs WHERE node = '$system'", 12, y0, 4, size=26,
                  desc="Gaming mode pauses the jobs on main; they show as paused until it ends."))
    P.append(stat("Waiting in Slurm (any system)", "SELECT pending AS jobs FROM slurm_meta", 16, y0, 4,
                  desc="Jobs Slurm has not placed yet (waiting for room or for a job they depend on)."))
    P.append(stat("Slurm data as of (UTC)", "SELECT generated AS at FROM slurm_meta", 20, y0, 4, size=14,
                  desc="The controller's last snapshot; it is taken every 2 minutes."))
    states = {"RUNNING": "blue", "SUSPENDED": "light-blue", "PENDING": "text", "COMPLETED": "green", "FAILED": "red", "CANCELLED": "orange", "TIMEOUT": "red",
              "OUT_OF_MEMORY": "red", "NODE_FAIL": "red", "ENDED (not seen)": "text", "done": "green", "failed": "red", "running": "blue"}
    P.append(table("Jobs on $system, newest first (Slurm jobs; on main also the campaign's tasks)",
                   "SELECT start, \"end\", 'Slurm' AS kind, name AS job, state, cpus, mem, elapsed, jobid FROM slurm_jobs WHERE node = '$system' "
                   "UNION ALL SELECT start, \"end\", 'campaign' AS kind, stage AS job, outcome AS state, NULL, NULL, duration_text, NULL FROM runs "
                   "WHERE '$system' = 'main' ORDER BY start DESC LIMIT 300",
                   0, y0 + 4, 16, 10, ["start", "end"],
                   "Pick the machine in the System menu at the top. Slurm jobs are kept permanently on the monitor host; the campaign's "
                   "tasks are the driver's runs on main.", [colored("state", states), width("kind", 90), width("jobid", 70)]))
    P.append(table("Waiting in Slurm (any system)", "SELECT jobid, name AS job, cpus, mem, reason, submit FROM slurm_jobs WHERE state = 'PENDING' "
                   "ORDER BY jobid", 16, y0 + 4, 8, 10, ["submit"], "Not yet on any machine; reason (Dependency), (Resources) or (Priority)."))
    _id[0] += 1
    P.append({"id": _id[0], "type": "text", "title": "Campaign controls", "gridPos": {"x": 12, "y": 6, "w": 12, "h": 3},
              "options": {"mode": "markdown", "content":
                          "**Start** runs the queue · **Pause** finishes the running task, then holds · "
                          "**Stop now** interrupts it (its seed repeats). Each asks first and is logged on main."}})
    return {
        "uid": "skybot-tests", "title": "SkyBot Tests", "tags": ["skybot", "campaign", "tests"], "timezone": "browser", "editable": True,
        "refresh": "5m", "schemaVersion": 39, "version": 4, "time": {"from": "now/w", "to": "now/w"},
        "timepicker": {"refresh_intervals": ["1m", "5m", "15m", "1h"]},
        "description": "The unattended test campaign on main, from the driver's own records: queue, history, calendar, crashes. ASS-013 section 20.",
        "templating": {"list": [{"name": "stage", "label": "Task", "type": "query", "datasource": DS, "refresh": 2, "includeAll": False, "multi": False,
                                 # the running task first, then the queue in order, then everything else that ever ran
                                 "query": "SELECT id FROM (SELECT id, priority FROM stages WHERE priority IS NOT NULL OR status IN "
                                          "('blocked', 'waits for a person') UNION SELECT DISTINCT stage, NULL FROM runs WHERE stage NOT IN "
                                          "(SELECT id FROM stages WHERE priority IS NOT NULL)) ORDER BY COALESCE(priority, 100000), id",
                                 "definition": "tasks", "current": {}, "sort": 0},
                                {"name": "system", "label": "System", "type": "custom", "query": "main,skybot,node1,node2",
                                 "current": {"text": "main", "value": "main", "selected": True}, "includeAll": False, "multi": False,
                                 "options": [{"text": h, "value": h, "selected": h == "main"} for h in ("main", "skybot", "node1", "node2")]}]},
        "annotations": {"list": []}, "panels": P}


if __name__ == "__main__":
    json.dump(build(), open(OUT, "w"), indent=1)
    print("wrote", OUT)
