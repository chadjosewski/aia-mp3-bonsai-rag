# QA quality spot check (run-004, tune half)

The brief asks for five questions per chunking configuration to be checked for natural phrasing
and a correct ground truth. Sample drawn with seed 5 from each configuration's tune half.

**Status: done, 2026-12-26.** Chad reviewed all 25 questions one at a time, each beside its reference answer and source passage, marking each ok / too easy / unclear / wrong source. Result: **24 ok, 1 unclear** (question 3 of `semantic_maxtok300`, number 13 in the verdict file), none too easy, none from the wrong source. Verdicts, numbered 1 to 25 in sheet order: `results/run-004/qa_review_chad.json`.

## fixed_size_chunk_size256_overlap50

| # | Question | Type | Part | Reference answer | Review |
| --- | --- | --- | --- | --- | --- |
| 1 | Which command do you use to turn on editing for a cost schedule? | factual | reference | bim.enable_editing_cost_items | ok |
| 2 | In the IFC Tester panel, what does the "Load from Memory" control do when checking a model? | procedural | chapters | It tests the open model. | ok |
| 3 | Which Bonsai command refreshes the available IFC materials so they can be mapped again? | factual | reference | bim.refresh_ifc_materials | ok |
| 4 | What should you do in Bonsai before sending a model out or merging it with other models? | procedural | chapters | Check that your own model is valid first. | ok |
| 5 | What options does the New IFC Project tool give you when starting a project in Bonsai? | factual | reference | It can start a project from a template such as metric, imperial, a demo building, or the New Project Wizard. | ok |

## fixed_size_chunk_size512_overlap100

| # | Question | Type | Part | Reference answer | Review |
| --- | --- | --- | --- | --- | --- |
| 1 | In Bonsai's Construction Scheduling work plans area, what does the "Work Plans Found" control tell you? | factual | reference | It shows how many work plans there are, or none. | ok |
| 2 | What do you need to have in place before creating drawings, and where are the SVG files saved? | procedural | chapters | You need a saved IFC file, and the SVGs are written next to it. | ok |
| 3 | Which Bonsai command imports the latitude and longitude from an IfcSite? | factual | reference | bim.import_lat_long | ok |
| 4 | What are the two supply air systems listed in the mechanical consultant's model, and which storeys do they belong to? | factual | chapters | SA-01 Supply air is on Level 1, and SA-02 Supply air is on the Ground Floor. | ok |
| 5 | How do you tag every currently selected element in the drawing? | procedural | reference | Use the Bulk Tag control. | ok |

## semantic_maxtok300

| # | Question | Type | Part | Reference answer | Review |
| --- | --- | --- | --- | --- | --- |
| 1 | In the resources list, how do you create a subcontract resource that sits at the top level rather than inside another resource? | procedural | reference | Use the Add SubContract control. | ok |
| 2 | How do you set up a search group to find the wall whose fire rating is REI 120 in the 23-classification.ifc file? | procedural | chapters | In Project Overview under Grouping and Filtering, add a Search Group, filter by Class with IfcWall, then add a Property filter for Pset_WallCommon > FireRating equal to REI 120. | ok |
| 3 | What does the Update Representation operator do when writing selected objects’ representations back to IFC, and what side effect can happen if it converts them to tessellation? | procedural | reference | It writes the selected objects’ representations to IFC, and tessellation conversion also removes material layer/profile set assignments. | unclear |
| 4 | Why might the load case show up empty after I add activities, and how do I fix the missing link to the analysis model? | troubleshooting | chapters | Bonsai fails to link the load case to the analysis model, so you need to assign the model’s LoadedBy to the IFC structural load case in the Python Console. | ok |
| 5 | How do I connect two MEP elements in Bonsai, and what does that command do? | procedural | reference | It connects the two selected elements using their nearest ports and adjusts them. | ok |

## sentence_sent5_overlap1

| # | Question | Type | Part | Reference answer | Review |
| --- | --- | --- | --- | --- | --- |
| 1 | How do you push selected Blender objects’ representations back into IFC, and what does the star in the operator name mean? | procedural | reference | Use the update representation operator; a star means the active IFC representation is not yet synced with Blender. | ok |
| 2 | How do you place the cutting plane for a wall so it sits 0.6 m below the top before adding a half-space solid? | procedural | chapters | Select the wall’s IfcExtrudedAreaSolid, place the 3D cursor on the wall 0.6 m below the top, and then add a Half Space Solid with Shift+A. | ok |
| 3 | What does the new filter mode let you do with search filters in the Spatial Decomposition list? | procedural | reference | It lets you chain filters with add, subtract, and intersect operations. | ok |
| 4 | How can you load the annotations for all checked drawings without changing views, and also select those annotations? | procedural | chapters | Use Shift+Ctrl-click to load the annotations of every ticked drawing without switching views; add Alt if you also want the annotations selected. | ok |
| 5 | What does the default load scheme do to the two color lists for animation tasks? | factual | reference | It fills both lists with preset colors for different task categories. | ok |

## structured_maxchars800

| # | Question | Type | Part | Reference answer | Review |
| --- | --- | --- | --- | --- | --- |
| 1 | In the schedule controls, what does the Unassigned button do? | factual | reference | It selects every element no cost item counts. | ok |
| 2 | How do you fix the warranty rule failure in IFC Tester so the walls pass on the next run? | procedural | chapters | Add a custom property row for KMU_Handover with Warranty set to 5 and measure type IfcCountMeasure, then apply the change and run IFC Tester again. | ok |
| 3 | Which Bonsai Git command is used to initialise a new repository? | factual | reference | ifcgit.createrepo initializes a Git repository. | ok |
| 4 | After adding Brick relationships for the AHU and temperature sensor, what do you click to update the Brick Viewer and store the changes? | procedural | chapters | Click Refresh Brick Viewer in Viewport, then Save in Project Info. | ok |
| 5 | Which new project option is shown as unavailable unless the project uses IFC4X3? | factual | reference | The option is greyed out because it needs an IFC4X3 project. | ok |
