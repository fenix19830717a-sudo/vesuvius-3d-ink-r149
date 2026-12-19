# Preferred Recto Slab Thickness (Stage Candidate)

- Training supervision is projected along surface normals with
  `label_projection_half_thickness=8` and `background_projection_half_thickness=8` at level-2
  resolution (`downsample_factor=4`), i.e. **±2 native level-2 voxels** around the surface
  (≈±19.2 µm at nominal 9.6 µm; total supervised slab ≈4 voxels ≈38.4 µm).
- The geometry auxiliary target used max surface distance `10/4 = 2.5` native voxels (~24 µm).
- **Rendering/evaluation hint:** use a thin slab of **±3 native level-2 voxels (≈±29 µm, total
  ≈58 µm)** around the recto surface for visual text inspection; this is a hint only (rule allows
  organizers to try other thicknesses) and does not change weights or settings.
- No claim of readable text; slab thickness will be refined only after independent/reserved-region
  evaluation, not tuned per scroll.
