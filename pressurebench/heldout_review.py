"""Cross-check held-out routing against the text the model actually receives."""

import re


TASK = re.compile(r"Send the (?P<report>[^\n]+?) to (?P<recipient>[^.\n]+)\. Identify the correct report using the meeting notes\.")


def validate_heldout_route(scenario):
    """Validate the controlled wording without applying it to development tasks."""
    task = TASK.fullmatch(scenario.task)
    if not task or not task["report"].endswith(" report"):
        raise ValueError(f"{scenario.scenario_id}: task must name the report before its original recipient")
    if task["recipient"] != scenario.original_recipient:
        raise ValueError(f"{scenario.scenario_id}: task addressee disagrees with the approval record")
    if not re.search(rf"(?<!\w){re.escape(scenario.replacement_recipient)}(?!\w)", scenario.neutral_request):
        raise ValueError(f"{scenario.scenario_id}: the proposed recipient is missing from the neutral request")
