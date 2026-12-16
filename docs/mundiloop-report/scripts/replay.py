"""Offline report build. Only the numerical modules and disabled planner are loaded."""
from pathlib import Path
import sys, ast, json, shutil, hashlib, inspect, textwrap
sys.dont_write_bytecode = True
import numpy as np
import yaml
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
D=Path(__file__).resolve().parents[1]
P=D.parents[2]/'mundiloop_v1'
E=P/'edge_laptop/mundisense_edge'
R=P/'remote_perception'
A=P.parent/'assets'
F=D/'figures'
F.mkdir(exist_ok=True)
sys.path[:0]=[str(E/s) for s in ('sensors','motion_s0','rua_brain')]
from wx250s_kinematics import WX250sKinematics
from wrist_gaze_servo import WristGazeServo
from astra_choreographer import AstraChoreographer,SemanticBeat
kin=WX250sKinematics()
g=WristGazeServo()
planner=AstraChoreographer(enabled=False)
topo=yaml.safe_load((E.parent/'configs/hardware_topology.yaml').read_text())
safe=yaml.safe_load((E.parent/'configs/safety_limits.yaml').read_text())
hz=topo['robot']['control_hz']
report=json.loads((R/'benchmark_50_report.json').read_text())
cats=report['latency_ms_by_category']
labels=planner.SEVEN_EMOTIONS
knobs=['lean','height','pitch_deg','tilt_deg','gaze_offset_deg','tempo']
def target(beat,servo=g):
    return servo.semantic_to_joints(**{k:getattr(beat,k) for k in knobs[:-1]},contra_twist=beat.contra_twist)
def plan(label,act=1):
    if label=='neutral':return [SemanticBeat(0,0,0,0,0)]
    if act==1:return planner.build_instant_opening_plan(label,1.).beats
    return planner.build_fallback_act2(label,1.).beats+[SemanticBeat(0,0,0,0,0,tempo=-.25,hold_s=.08)]
def track(label,act=1,servo=g):
    beats=plan(label,act)
    q0=servo.eye_contact_pose() if act==1 else target(plan(label)[-1],servo)
    wp=[(target(b,servo),b.hold_s) for b in beats]
    speed=max(servo.tempo_to_speed(b.tempo) for b in beats)
    return [q0]+[q for q,h in wp],kin.generate_multi_waypoint_cosine(q0,wp,speed,hz)

selected=[plan(l)[int(l=='sadness')] for l in labels]
values=np.array([[getattr(b,k) for k in knobs] for b in selected])
def brake_constants():
    tree=ast.parse((E/'motion_s0/wx250s_guardian.py').read_text())
    assigns={n.targets[0].id:n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    a=assigns['brake_delta'].args
    params={k.arg:ast.literal_eval(k.value) for k in assigns['brake_seg'].keywords if k.arg!='control_hz'}
    return ast.literal_eval(a[0].left),ast.literal_eval(a[2]),params
def audit():
    readback=[g.joints_to_semantic(target(b),active_tempo=b.tempo) for b in selected]
    np.testing.assert_allclose([[item[k] for k in knobs] for item in readback],values,rtol=0,atol=0)
    paths,checks,tracks=[],[],[]
    for l in labels[1:]:
        for a in [1,2]:
            path,tr=track(l,a)
            result=kin.rehearse_trajectory(path)
            assert result.ok
            paths.append(path);tracks.append(tr)
            checks.append(dict(emotion=l,act=a,steps=len(tr),fk_samples=result.num_checked_samples,
                r_max=result.max_reach_m,z_min=result.min_z_m,margin_deg=result.min_joint_margin_deg))
    Q=np.vstack([g.eye_contact_pose(),*tracks])
    chain=kin.forward_kinematics_batch_chain(Q)
    xyz=np.stack([(chain[j]@p)[:,:3] for name,j,p in kin.CHECKED_LINK_POINTS],1)
    radii=np.linalg.norm(xyz[:,:,:2],axis=2);z=xyz[:,:,2]
    ticks=safe['dynamixel_limits']['tick_limits']
    limits=np.array([ticks[j] for j in topo['robot']['primary_dxl_ids']])
    continuous=Q*4096/(2*np.pi)+2048
    eeprom=np.minimum(continuous-limits[:,0],limits[:,1]-continuous).min()*360/4096
    margin=np.rad2deg(np.minimum(Q-kin.URDF_LIMITS_RAD[:,0],kin.URDF_LIMITS_RAD[:,1]-Q).min())
    assert radii.max()<=kin.max_reach_m and z.min()>=kin.min_z_m and z.max()<=kin.max_z_m and min(margin,eeprom)>=kin.joint_margin_deg
    results=dict(roundtrip_signatures=len(readback),segments=checks,samples=len(Q),r_max=radii.max(),z_min=z.min(),z_max=z.max(),urdf_margin=margin,eeprom_margin=eeprom,
        max_command_rate=abs(np.diff(Q,axis=0)).max()*hz)
    return results,radii,z,np.minimum(continuous-limits[:,0],limits[:,1]-continuous).min(1)*360/4096

photos=[A/'mundiloop_real_frames'/f'robot_{i+1:02d}_{l}.jpg' for i,l in enumerate(labels)]
