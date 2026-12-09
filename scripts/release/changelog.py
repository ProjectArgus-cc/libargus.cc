"""Extract bounded, sanitized per-version release notes from CHANGELOG.md."""
import re
from pathlib import Path
from catalog import ROOT

MAX_RELEASE_NOTES_CHARS = 60_000
_REF_LINK_RE = re.compile(r'^\[[^\]]+\]:\s+https?://', re.MULTILINE)


def extract_release_notes(ver, path=None):
    """Return the Markdown body of '## [<ver>]' in CHANGELOG.md, or None if absent."""
    if not ver or not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', ver):
        raise ValueError(f'Invalid semantic version for changelog lookup: {ver!r}')
    changelog_path = Path(path) if path is not None else ROOT / 'CHANGELOG.md'
    if not changelog_path.is_file():
        return None
    text = changelog_path.read_text(encoding='utf-8').replace('\r\n', '\n')
    header_re = re.compile(rf'^##\s+\[{re.escape(ver)}\](?:\s+-\s+.*)?\s*$', re.MULTILINE)
    match = header_re.search(text)
    if not match:
        return None
    rest = text[match.end():]
    next_section = re.search(r'^##\s+\[', rest, re.MULTILINE)
    section = rest[:next_section.start()] if next_section else rest
    ref_links = _REF_LINK_RE.search(section)
    if ref_links:
        section = section[:ref_links.start()]
    notes = section.strip()
    # Strip trailing horizontal rule separator between changelog versions
    notes = re.sub(r'(?:\n+---\s*)+$', '', notes).strip()
    if not notes:
        return None
    if '<!-- argus-state' in notes:
        raise ValueError('CHANGELOG.md release notes must not contain internal argus-state marker')
    if len(notes) > MAX_RELEASE_NOTES_CHARS:
        raise ValueError(
            f'CHANGELOG.md release notes for {ver} ({len(notes)} chars) exceed limit ({MAX_RELEASE_NOTES_CHARS})'
        )
    return notes
