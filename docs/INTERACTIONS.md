# Interaction specification

This is a sovereign desktop workspace: the model stays central while inspection and repair controls stay adjacent. Derived from the interaction-design skill's state, feedback, error prevention and undo principles.

## States and transitions

| State | Primary action | Feedback / recovery |
| --- | --- | --- |
| Empty | Open mesh or practice part | Drag/drop target, visible format support |
| Loading / analyzing | Cancel | Stage, progress, elapsed time; current document stays intact |
| Ready, open boundaries | Select opening → Preview | Amber x-ray boundaries, synchronized selection list, focus on click |
| Ready, edges closed | Inspect / Export | Qualified topology status, limitations visible |
| Preview | Compare → Apply | Cyan proposed surface, triangle count, skipped-loop reasons; Discard / Escape |
| Applying / cleaning | Cancel | Original document retained until successful atomic state replacement |
| Modified | Undo / Export | Unsaved repairs indicator, two undo steps |
| Exporting | Cancel | Temporary output; publish only when complete; no clobber |
| Failed | Dismiss, correct input, retry | Persistent actionable message; current document preserved |
| Leave with edits / preview / running work | Keep working or discard | A modal appears only for losing unexported work |

Only one worker operation can run at a time. Mutating triggers and exports are disabled during work; camera and view controls remain available. Exports are disabled while a preview is pending so the exported geometry cannot contradict the visible proposal. A cancelled operation returns to the previous document; a cancelled Apply retains its preview.

## Selection and repairs

- Amber loops are open boundaries, not all defects. X-ray display and the 60,000-edge overlay limit are labeled in the viewport. The full loop list and full-resolution repair data remain available.
- Checkbox toggles membership. Clicking a list item selects and focuses it. Viewport click selects the nearest projected edge within 10 logical pixels; Shift-click adds a selection. No click silently fills an opening.
- “Select all” is explicit. Large intentional openings are not preselected. All candidate caps must pass geometric validation.
- Preview reports what will change, allows visibility comparison, and exposes rejected loops individually. Applying is reversible, so there is no confirmation dialog for Apply.
- Clean exact seams is an explicit additional action, with its possible effect on touching shells explained next to the button.

## View controls and responsiveness

Orbit with left drag, pan with right/middle/Shift drag, zoom with scroll. Visible Fit, Top, Front, Solid/Wireframe and Section controls supplement shortcuts. F fits; W toggles wireframe; double-click fits. View changes never alter export geometry.

Worker progress appears immediately and refreshes about every 80 ms. Progress is per stage, not a falsely precise total ETA. Compute/import/export batches support cancellation. Parallel sorting and a single polygon triangulation finish before the next cancellation check. There are no blocking decorative animations; normal control transitions are 120 ms.

Fast navigation draws a bounded sample while moving and restores full detail at rest. The label explicitly changes during the sampled view. The optional section is a visual clipping plane, not a cut operation.

## Keyboard and accessibility

Native egui controls support keyboard focus, visible focus/selection strokes and disabled states. Text and counts accompany issue colors. Shortcuts are available in the help panel. The custom 3D viewport remains a visual spatial interaction; this release has not undergone a full screen-reader accessibility audit.
