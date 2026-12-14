# 05 electronics

Phase 3, the brain, buffer, kill switch and the controls for this shit. See specs/mac-v1.md. All approx.

## //Q&A I gave myself based on research.

**Q:** What computer runs Mac, and why?  
**A:** Main computer could be my jetson orin nano. abt time i gave it some life. But then I remembered the Pi 4, it's not dead dead, it just needs the SD card reflashed to revive. For V1 lets run on the Pi, as its cheap and if the model were to fall the losses wouldnt be so detremental. Can't get an SSD for the Pi because prices and the hat adds to space consumption. So SD it is, read-only root and clean shutdowns so it doesn't die the same way twice. Jetson comes later if I add vision.

**Q:** What if the main battery dies or the Pi freezes?  
**A:** If anything lets add a buffer. Small battery linked to ESP32 which also could work as watchdog. It has its own small dedicated battery which is a buffer for the pi and if main battery dies it will use the small battery as buffer to shutdown safely. Needs a power-path chip so the two batteries never feed each other. And the ESP32 sits on the CAN bus so it can tell the motors to sit down without the Pi.

**Q:** What does the kill switch do?  
**A:** Yes, triangle on PS5 controller means killswitch. But the power button on the ps5 controller means safe on and off shutdown sequence and activation sequence. And I agree when disconnected by not getting a response from watchdog it will do shutdown sequence. I said ballpark 5 seconds but that's like 14 m at trot speed, way too long. More like 0.3 to 0.5 s to sit down, shutdown sequence after.

**Q:** How do I drive him?  
**A:** Typical left stick is turning and L2 is backwards R2 is forwards. Just analog it with the L2 R2, they have gradual response. And we need a gradual buildup to speed cus if i full launch from standstill itll just run full speed at standstill, causing instability. So a ramp. Sidestep can wait.

**Q:** Which driver board do the motors get?  
**A:** Hmmm lets sit loosely. But for now the MIT Mini Cheetah driver, as its better reference. Open source, STM32 plus a gate driver chip, one per motor on the CAN bus. Nothing hard locked, V2 might go off-the-shelf FOC (ODrive, moteus, VESC style) since that's the more realistic route.
**Q:** Last resort, does Mac get a physical power cut or software kill only?  
**A:** A cus i recall Cheetah 3 also having it. Big physical switch on the back that cuts the main battery from the motors. Pi and ESP32 stay on their own battery so the Pi still shuts down clean. Cutting motor power drops the legs limp, so it's the last resort after triangle's controlled sit. Stanford Doggo does the same, a relay between the batteries and the power board with a push button.
**Q:** Where does the speed stage cap (walk, trot, full send) get set?  
**A:** B. Change it live with the D-pad, up and down. The stage caps what a full squeeze of R2 means. A mis-press mid-run could bump the stage, so I suppose have safety guards. Hold up for 3 s to go up a stage. Going down is a quick tap, since the D-pad sits under the same thumb that steers and slowing down is always safe.

## //Locked in for Mac rn
- Pi 4 brain for v1, Orin Nano later
- ESP32 watchdog with its own battery, on the CAN bus
- Triangle = kill (sit then limp), PS button = arm and safe shutdown
- Link lost = sit in ~0.3-0.5 s, shutdown after
- R2/L2 analog drive, left stick turns, speed ramps up gradually
- V1 driver reference: MIT Mini Cheetah open source driver, loosely. V2 may go off-the-shelf FOC
- Physical power cut on the back (battery to motors only), last resort after triangle
- Speed stage (walk, trot, full send) changed live with the D-pad, hold up 3 s to go up, quick tap down to go down
