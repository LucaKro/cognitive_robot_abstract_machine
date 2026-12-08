---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Wrenches and the force a joint feels

A `Wrench` is a force together with a torque, both along the axes of one reference frame
{cite:p}`lynch2017modern` (section 3.4). The torque is taken about the origin of that frame, so it
includes the moment of the force about the origin: a force $f$ that acts at a point $r$ comes with the
torque $m = r \times f$. A force/torque sensor at a robot's wrist measures a wrench in its own frame.

## The force a wrench exerts along a joint

A joint with one degree of freedom moves its child along a `ScrewAxis` $\mathcal{S}$, explained in
{doc}`rates_of_motion`. A wrench $\mathcal{F}$ on the child, in the same frame, exerts the generalized
force $\tau = \mathcal{S}^\top \mathcal{F}$ along the joint, the power it delivers per unit of the joint's
velocity: a torque about a hinge, a force along a slide. `Wrench.generalized_force` computes it.

```{code-cell} ipython3
import numpy as np

from krrood_spatial_math.spatial_types import ScrewAxis, Vector3Dimensional, Wrench

lever_arm = Vector3Dimensional(0.75, 0.0, 0.0)
pull = Vector3Dimensional(0.0, 10.0, 0.0)
wrench_on_handle = Wrench(torque=lever_arm.cross(other=pull), force=pull)
hinge = ScrewAxis(rotation_per_unit_position=Vector3Dimensional(0.0, 0.0, 1.0))

print(np.ravel(wrench_on_handle.generalized_force(screw_axis=hinge).to_np())[0])
```

A pull of 10 N on a handle 0.75 m from the hinge turns the door with 7.5 N m.

## Changing the frame

A `HomogeneousTransformationMatrix3Dimensional` re-expresses a twist, a screw axis or a wrench in its
reference frame, as it does a vector. With the transformation's rotation $R$ and position $p$, a twist or screw
axis $(\omega, v)$ becomes $(R\omega,\ Rv + p \times R\omega)$, the adjoint map, and a wrench $(m, f)$
becomes $(Rm + p \times Rf,\ Rf)$ {cite:p}`lynch2017modern` (sections 3.3.2 and 3.4). The generalized
force does not depend on the frame both are given in, so a wrench measured at the wrist and a joint's
screw axis can be compared in whichever frame is convenient.

```{code-cell} ipython3
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional

hinge_T_wrist = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.75, yaw=np.pi / 2)
wrench_at_wrist = Wrench(force=Vector3Dimensional(10.0, 0.0, 0.0))

wrench_in_hinge_frame = hinge_T_wrist @ wrench_at_wrist
print(np.ravel(wrench_in_hinge_frame.generalized_force(screw_axis=hinge).to_np())[0])
```

The wrist sits on the handle, turned by 90 degrees, so its x axis points along the hinge frame's y axis:
the same pull, measured at the wrist, again turns the door with 7.5 N m.
