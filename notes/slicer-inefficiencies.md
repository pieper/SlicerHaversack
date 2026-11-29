# Slicer inefficiencies and pitfalls found while building Review

These were found in Slicer 5.12.4 (macOS, VTK 9.6.1) while making Haversack Segment's Review tab
responsive. Line numbers are in Slicer `main` at `9a54dda46f`.

**The scene.** One patient region with 9 time points loaded:
- each time point is a 512×512×753 CT, 2 node segmentations (about 25 segments each) and a
  73-segment anatomy segmentation;
- the timeline layout has one row per time point (axial, sagittal, coronal and 3D). After
  switching layouts the scene holds 27 slice nodes and 13 3D view widgets.

**How it was measured.** Timings come from Python (`time.time()` around the calls). Call stacks
come from `sample <pid>` on the main thread.

Each entry gives the symptom, the cause in Slicer's code, the workaround used in this repository
(`HaversackSegment/HaversackSegmentLib/review.py`), and an idea for a Slicer fix. They are
candidates for issues or pull requests.

## 1. Every MRML change forces a synchronous render of every view

**Symptom.** Every modification renders every view synchronously; nothing is coalesced. With
about 40 views in the scene:
- one `SetSliceOffset` costs about 28 ms, even in a view that shows no volume;
- setting 5 linear transforms costs 1.1–1.6 s;
- switching the selected track in the timeline (transforms, opacities, slice positions on 9
  rows) costs 6.1 s.

**Cause.**
- `vtkMRMLSliceLogic::ProcessMRMLLogicsEvents` (`Libs/MRML/Logic/vtkMRMLSliceLogic.cxx:591-613`)
  wraps every slice-layer update in `appLogic->PauseRender()` / `ResumeRender()`. The comment
  says the intent is to avoid intermediate renders.
- But when no outer pause is active, `ResumeRender` goes through
  `qSlicerApplication::setRenderPaused(false)` → `qMRMLLayoutManager::setRenderPaused`
  (`Libs/MRML/Widgets/qMRMLLayoutManager.cxx:1223`) → `ctkVTKAbstractView::resumeRender`. That
  calls `forceRender()` on every view with a pending request.
- The volume, transform and segmentation logic paths hit the same pause/resume pair. So a
  scheduled render, which would be coalesced, becomes an immediate one, once per modified node.

**Workaround.** Batch every group of changes in `slicer.util.RenderBlocker()`:
- 5 transforms: 1.5 s → 0.5 s;
- track switch: 6.1 s → 0.7 s.

**Fix idea.** Have `resumeRender` call `scheduleRender()`, not `forceRender()`. Or only render the
views whose own pipeline changed.

## 2. Segmentations' 2D displayable manager rebuilds every segment on a transform change, hidden or not

**Symptom.** Realigning 5 rows (one transform each) costs about 60 ms more when each row's
73-segment anatomy segmentation sits under the transform. That segmentation's display visibility
is off.

**Cause.** `vtkMRMLSegmentationsDisplayableManager2D::vtkInternal::UpdateDisplayableTransforms` →
`UpdateDisplayNodePipeline` runs for every segment's pipeline in every slice view. It doesn't
check that the display node is hidden. In the main-thread samples it is about half of
`SetMatrixTransformToParent`.

**Workaround.** Never-displayed segmentations are kept out of the transform hierarchy, and their
display node is restricted to a view ID that doesn't exist. That one change cut a 5-row
realignment from 256 to 195 ms.

**Fix idea.** Skip pipeline updates for display nodes that aren't visible in the view, and
refresh them when they become visible. Update the reslice transform once per segmentation, not
once per segment.

## 3. Changing a segmentation's opacity rebuilds every segment's pipeline

**Symptom.** Setting `SetOpacity` on 6 segmentation display nodes (about 25 segments each) costs
61 ms. A per-frame cross-fade of the nodes can't run at frame rate.

**Cause.** The display node's Modified event goes through the same `UpdateDisplayNodePipeline` for
each segment, in each view (2D and 3D). Only the actors' opacity actually changes.

**Workaround.** The fade sets the nodes' opacity in steps of 0.1, and only on the two time points
being faded. The CT fades smoothly through the foreground opacity.

**Fix idea.** When only opacity or visibility changed, update the actor properties and skip
rebuilding the pipeline.

## 4. A script's change to a slice composite node becomes a linked "interaction"

**Symptom.** A programmatic `SetForegroundOpacity` on 3 linked composite nodes costs about 10 ms
per view. The opacity is also broadcast to the other linked views, as if the user had dragged the
slider.

**Cause.** `qMRMLSliceControllerWidgetPrivate::updateWidgetFromMRMLSliceCompositeNode`
(`Libs/MRML/Widgets/qMRMLSliceControllerWidget.cxx:926`) sets the opacity slider without blocking
its signals. The slider's `valueChanged` (connected at line 214) calls
`qMRMLSliceControllerWidget::setForegroundOpacity` (line 2060). That wraps the set in
`StartSliceCompositeNodeInteraction(ForegroundOpacityFlag)` / `End…`, and
`vtkMRMLSliceLinkLogic` then broadcasts it.

**Workaround.** None yet; we pay about 25 ms per frame for the 3 views.

**Fix idea.** Block the slider's signals (`QSignalBlocker`) while updating widgets from MRML.
Probably the other sliders and selectors in `updateWidgetFromMRMLSliceCompositeNode` too.

## 5. Corner-annotation text re-layout reloads the font on every render

**Symptom.** In the 4-up cross-fade, about half of each frame is
`vtkCornerAnnotation::RenderOpaqueGeometry` → `vtkTextMapper::GetSize` →
`vtkFreeTypeTools::LookupFace` → `FT_New_Memory_Face` / `T1_Face_Init`: the font is parsed again.
Hiding Data Probe's bottom-left layer line took a frame from 179 to 111 ms.

**Cause.**
- Data Probe's `SliceViewAnnotations.makeAnnotationText`
  (`Modules/Scripted/DataProbe/DataProbeLib/SliceViewAnnotations.py:439`) prints the foreground
  opacity as a percentage. So the text changes whenever the opacity does.
- `vtkCornerAnnotation` then searches font sizes to fit the viewport. With about 30 views of
  different sizes, the sizes and faces overflow `vtkFreeTypeTools`' FreeType cache (its
  `MaximumNumberOfSizes` / `MaximumNumberOfFaces` defaults). Faces get evicted and reopened.

**Workaround.**
- While the animation plays, Data Probe's bottom-left text is turned off, and restored on pause.
- Our own corner text changes at most 4 times a second, its numbers rounded.

**Fix ideas.**
- Raise the FreeType cache limits when the application starts (they must be set before first
  use).
- Have `vtkCornerAnnotation` cache the fitted font size per viewport size and text length.
- Drop the opacity from Data Probe's layer line, or round it.

## 6. Depth peeling triples the 3D view's cost for a few translucent segmentations

**Symptom.** The 4-up 3D view showing 6 visible segmentations (translucent nodes) renders in
41 ms with depth peeling and 16 ms without.

**Workaround.** Depth peeling is off while the animation plays and restored when it pauses.

**Fix idea.** Probably none in Slicer. Maybe an option to use plain alpha blending during
interaction or animation, the way volume rendering lowers its quality while interacting.

## 7. Views from earlier layouts stay alive, and `threeDWidget(0)` can be one of them

**Symptom.**
- After showing the 9-row timeline and switching back to the 4-up,
  `layoutManager.threeDWidget(0)` is the hidden view `T43D`, not the 4-up's view `1`. Code that
  shows things "in the 3D view" by index silently shows them nowhere.
- `JumpAllSlices` and the link logic also visit the hidden rows' slice nodes in the same view
  group.

**Cause.** `qMRMLLayoutManager` keeps every view widget and view node it ever made. Indexes follow
creation order, not the current layout.

**Workaround.**
- Look 3D views up by layout name (`"1"`) and visibility.
- Iterate only visible slice widgets.

**Fix ideas.**
- Document that indexes include hidden views.
- Add a "views in the current layout" accessor.
- Consider releasing view widgets that no layout has used for a while.

## 8. A layout's `default` view properties apply only to views it creates

**Symptom.** After the layout XML for an existing layout ID is changed (here, every row's
`viewgroup` from `k+1` to `1`), views that already exist keep their old view group.

**Cause.** `vtkMRMLLayoutLogic` (`Libs/MRML/Logic/vtkMRMLLayoutLogic.cxx:1902-1917`) applies
`action="default"` properties only to new views and `action="relayout"` ones to existing views.
This works as designed, but it is easy to miss.

**Workaround.** Set the view groups in code after switching layout.

**Fix idea.** Document it next to the layout XML examples.

## 9. Node IDs are reused after `mrmlScene.Clear()`

**Symptom.** A Python object still holding a removed node reports its old ID, for example
`vtkMRMLScalarVolumeNode2`. After `Clear()`, a new node can be given that same ID, so a check by
ID matches the wrong node. Our self-test hit this: a stale tool whose rows were gone took mouse
presses meant for the test's new volume.

**Workaround.** Compare nodes by identity and check `node.GetScene()`. Drop all references when
the scene closes (`EndCloseEvent`).

**Fix idea.** Probably a documentation note only. Alternatively, don't reset the unique-ID
counters on `Clear()`.

## 10. Log noise while loading segmentations

**Symptom.** Hundreds of lines per Review load:
`qSlicerSubjectHierarchySegmentationsPlugin::updateAllSegmentsFromMRML: Unable to find subject
hierarchy item for segmentation node … so per-segment subject hierarchy node cannot be created`.
That's one per segment, for segmentations loaded with `slicer.util.loadSegmentation`. Loading 9
time points takes 85–90 s, and how much of that this costs hasn't been measured.

**Cause.** The plugin reacts to segment-added events before the segmentation's subject hierarchy
item exists.

**Fix idea.** Defer per-segment items until the node's item is created, or log once per node.

## 11. A leaked render pause wedges a view, and nothing can tell

**Symptom.** After a session of Local align drags and module reloads, the 4-up's 3D view stopped
rendering. Rotating and zooming moved the camera, but nothing was drawn. A scheduled render
never completed, while `forceRender()` still drew. One `setRenderPaused(False)` brought the view
back, so one pause was outstanding.

**Cause.** `ctkVTKAbstractView` counts `pauseRender()` / `resumeRender()` calls, and while the
count is above zero it drops scheduled renders. Python can't read the count: there is no
`isRenderPaused` or `pauseRenderCount` in the wrapping, only `pauseRender` and
`setRenderPaused`. So code can't check or repair a leak. The pause was ours: the drag tool pauses
the 3D views while the button is down, and some path skipped the matching resume.

**Workaround.** Pause and resume only through one helper that records exactly what it paused.
Resume in `finally` on both the press and the release paths. The self-test checks that the 3D
view still renders after a drag, and after a press whose alignment raises an error.

**Fix ideas.**
- Expose the pause count (or an `isRenderPaused()`) to Python.
- Log a warning when a view has been paused for more than a few seconds.
- Make `slicer.util.RenderBlocker` accept specific views, so per-view pauses get the same
  context-manager safety.

## Not Slicer's, for the record

- Our own leak: a self-test that failed before its `try/finally` left its interactor observers
  installed. A later run then found the stale tool taking the press. Fixed by putting all setup
  inside the `try`.
- `vtkMRMLTransformNode::GetMatrixTransformToParent()` with no argument is deprecated, and every
  call logs a warning. Use the `GetMatrixTransformToParent(vtkMatrix4x4)` form.
