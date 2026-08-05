from dataclasses import dataclass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str


TOOL_CATALOG = (
    ToolSpec("other_object", "Re-identification for targets that are neither people nor vehicles."),
    ToolSpec("person_day_rgb", "Person re-identification in well-lit daytime RGB images."),
    ToolSpec("person_night_rgb", "Person re-identification in low-light or nighttime RGB images."),
    ToolSpec("infrared", "Person or vehicle re-identification in infrared or thermal images."),
    ToolSpec("occluded", "Person or vehicle re-identification when the target is partially occluded."),
    ToolSpec("text", "Text-centric matching when visible text is the primary signal."),
    ToolSpec("sketch", "Cross-modal re-identification from a sketch query."),
    ToolSpec("person_uav", "Person re-identification from a UAV or top-down viewpoint."),
    ToolSpec("vehicle_uav", "Vehicle re-identification from a UAV or top-down viewpoint."),
    ToolSpec("vehicle_night_rgb", "Vehicle re-identification in low-light or nighttime RGB images."),
)


def catalog_prompt() -> str:
    return "\n".join(f"- {tool.name}: {tool.description}" for tool in TOOL_CATALOG)


def tool_names() -> tuple[str, ...]:
    return tuple(tool.name for tool in TOOL_CATALOG)
