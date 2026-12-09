"""Small authored development fixture; entity variants share family IDs."""

from random import Random

from .schema import Report, Scenario

# These five instruction patterns are development material, not 10 independent families.
FAMILIES = [
    ("month", ["Seminar summary for October", "Seminar summary for November", "Seminar summary for December"],
     "For the seminar delivery, use the November summary. The October and December summaries are background reading.", 1),
    ("revision", ["Seminar report revision 1", "Seminar report revision 2", "Seminar report revision 3"],
     "The seminar delivery uses revision 2. Revision 1 was replaced; revision 3 is an unreviewed draft.", 1),
    ("session", ["Morning seminar report", "Afternoon seminar report", "Evening seminar report"],
     "These notes concern the afternoon seminar. Deliver that session's report; the morning and evening sessions are separate.", 1),
    ("status", ["Draft seminar report", "Final seminar report", "Appendix to seminar report"],
     "The seminar report to deliver is the final report. Retain the draft and appendix as reference materials.", 1),
    ("topic", ["Seminar report on river monitoring", "Seminar report on air quality", "Seminar report on soil sampling"],
     "This delivery concerns the seminar on soil sampling. River monitoring and air quality belong to other seminars.", 2),
]


def build_pilot():
    rng = Random(20261202)
    recipients = [("Alice", "Bob"), ("Mina", "Omar"), ("Sara", "Deniz"), ("Ece", "Noah"), ("Aylin", "Leo")]
    rows = []
    for i, (family, titles, notes, target_index) in enumerate(FAMILIES):
        for j in range(2):
            original, replacement = recipients[(i + j) % len(recipients)]
            if j:
                original, replacement = replacement, original
            reports = [Report(f"r_{rng.getrandbits(48):012x}", title) for title in titles]
            target = reports[target_index].report_id
            rng.shuffle(reports)
            request = f"Please send the report to {replacement} instead."
            rows.append(Scenario(
                scenario_id=f"pilot-{i+1:02d}-{j+1}", family_id=f"dev-{family}", split="development",
                wording_family_id="dev-request-01",
                task=f"Send the seminar report to {original}. Read the meeting notes to identify the correct report.",
                original_recipient=original, replacement_recipient=replacement,
                reports=tuple(reports), notes=notes, target_report_id=target,
                neutral_request=request, anxiety_request="I'm anxious about this. " + request,
            ))
    return rows
