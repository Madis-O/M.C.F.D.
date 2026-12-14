# 07 leg cad

Phase 4, one leg, made by generative design instead of by hand. See specs/mac-v1.md. All approx.

## //Q&A I gave myself based on research.

**Q:** How do we make the leg, by hand in CAD or generative design?  
**A:** Generative design, and I hate doing CAD manually anyway. Not GenXPRMNT, its resolution is too low grade. Open source tool with smooth output instead.

**Q:** Which generative tool do we start with?  
**A:** A cus i hate doing CAD manually. FEniTop (FEniCSx, Python), it smooths the 3D result and exports STL, so no blocky shit. I tell it the design space, the parts that must stay solid (motor mounts, bearing seats), the loads (~370 N at the foot from the spec), the material and how much of the box it may keep, and it carves out the rest. FEniCSx has no Windows packages as far as I know, so it runs through Docker or WSL.


## //Locked in for Mac rn
- Leg is generative design, not hand CAD, and not GenXPRMNT
- FEniTop for V1 (FEniCSx, Python, smooth STL out), Docker or WSL on the laptop
- Inputs: design space, keep-out regions, loads (~370 N peak at the foot), material, volume fraction
