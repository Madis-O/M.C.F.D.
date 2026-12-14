# 06 budget and v1

Phase 3, what Mac costs and what V1 actually is. See specs/mac-v1.md. All approx.

## //Q&A I gave myself based on research.

**Q:** Does the ~25 kg guess survive twelve motors, a battery, a frame and all the electronics?  
**A:** On paper yeah. Each actuator (motor, 6:1 gearbox, driver, housing) lands around 0.8 kg, so twelve is ~9.6 kg. Battery ~1.8 kg, body frame ~3 kg, legs and feet ~2 kg, roll cage ~1.5 kg, Pi, ESP32 and wiring ~2 kg. That's ~20 kg, and with ~25% margin for the stuff I forgot it's right at ~25 kg. Tight, but it holds with ONE battery. The second pack in the bay pushes it to ~27 kg.

**Q:** What do the motors cost, and does that wreck the plan?  
**A:** Hacked drone motors because shits cheaper and probably works just as well, and I found some for ~75 myself, B2B on Alibaba is fine by me. But the ones that actually give 40-50 Nm at the joint are the big wide ones (MN8014 class, ~245 EUR each, ~3k EUR for twelve) and the cheap ~75-100 EUR ones (BE8108, same size as the U8 Lite) are Mini Cheetah size, so more like 17-20 Nm at 6:1. Cheap motors mean a smaller dog, big motors mean a bigger bill. yk. fuck it we'll paper this one. V2 will be realistic. V1 will be what we want.

**Q:** So what's V1 and what's V2?  
**A:** V1 is the paper dog, no budget cap, built around what we want: ~25 kg, ~40-50 Nm joints, 6:1, 24 V. V2 is the realistic one that actually gets built: cheap Alibaba drone motors, a sample bench-tested first before ordering twelve, probably smaller and lighter, 48 V once it proves itself.

**Q:** Do we pin V1 to a real motor or to a requirement?  
**A:** A seems good. Spec it by requirement: ~7.5 Nm peak at the motor, ~100 mm wide pancake, ~0.5 kg, low KV, 24 V. One real motor as a reference only (MN8014 gives ~30 Nm at the joint, MN8017 maybe ~36, so I need a wider stator than both). It's paper anyway, V2 picks a real part from what's cheap and tested.

## //Locked in for Mac rn
- V1 = paper design, no budget cap, what we want
- V2 = realistic buildable version, budget-aware
- ~25 kg holds on paper with one battery (~20 kg sum + ~25% margin), second pack pushes it to ~27 kg
- V2 motor idea: cheap Alibaba drone motors (BE8108 class, ~77-100 EUR), order one sample and bench test it first
- V1 motor is a requirement, not a part: ~7.5 Nm peak, ~100 mm pancake, ~0.5 kg, low KV, 24 V
