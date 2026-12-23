"""Shared doctor JSON schema, version 1. Same file in every doctor CLI; see
ros2-doctor-tools/docs/json_schema.md. Pure functions, no dependencies."""
SCHEMA_VERSION = 1
_SEV = {'ERROR': 'error', 'FAIL': 'error', 'WARN': 'warn', 'WARNING': 'warn'}


def severity(level):
    """Tool level (ERROR, WARN, OK, SKIP, INFO, any case) to error | warn | info."""
    return _SEV.get(str(level).upper(), 'info')


def finding(code, level, message, evidence=None):
    return {'code': code, 'severity': severity(level), 'message': message, 'evidence': dict(evidence or {})}


def status_of(findings):
    sev = {f['severity'] for f in findings}
    return 'error' if 'error' in sev else 'warn' if 'warn' in sev else 'ok'


def shared_fields(tool, version, findings, exit_code=None):
    """The schema keys for a list of finding dicts (as built by `finding`)."""
    st = status_of(findings)
    return {'schema_version': SCHEMA_VERSION, 'tool': tool, 'version': version, 'status': st,
            'exit_code': (1 if st == 'error' else 0) if exit_code is None else exit_code,
            'findings': findings}


def envelope(tool, version, items, exit_code=None):
    """items: iterable of (level, code, message[, evidence])."""
    return shared_fields(tool, version, [finding(i[1], i[0], i[2], i[3] if len(i) > 3 else None) for i in items],
                         exit_code)


def pkg_version(dist, default='unknown'):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return default
