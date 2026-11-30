/* Simulated patient data. Replace with your live feed. site must match a name in SITES (app.js). */
window.BEDS=[
 {id:'ICU-BED-01',detail:'Relaxed facial expression with no guarding; tolerating repositioning and care without grimace or protective movement.',status:'Calm',level:'calm',score:1.2,peak:2.0,trend:'stable',site:'Upper back (rear)',activeZone:'NONE',
  title:'No acute pain behaviors',conf:94,guide:'Continue routine monitoring and reassess per protocol.',
  facs:[['Brow furrow','AU4',12],['Eye squeeze','AU6/7',8],['Lip grimace','AU9/10',10],['Body agitation','CPOT',15]],
  rass:{score:0,label:'Alert & calm',rows:[['18:54',0],['18:56',0],['18:58',0]]}},
 {id:'ICU-BED-02',detail:'Brief brow tension on movement of the left leg that settles at rest; no guarding of the chest or abdomen.',status:'Calm',level:'calm',score:2.1,peak:2.8,trend:'stable',site:'Left knee (front)',activeZone:'LEFT_LOWER_LIMB',
  title:'Low-grade discomfort — left knee',conf:88,guide:'Offer repositioning; reassess comfort in 30 minutes.',
  facs:[['Brow furrow','AU4',22],['Eye squeeze','AU6/7',18],['Lip grimace','AU9/10',20],['Body agitation','CPOT',25]],
  rass:{score:0,label:'Alert & calm',rows:[['18:54',0],['18:56',0],['18:58',0]]}},
 {id:'ICU-BED-04',detail:'Brow lowering and eye tightening with guarding of the left chest and shoulder. Intensity has risen over the last few minutes and has not eased since the last analgesic dose.',status:'Critical',level:'critical',score:7.7,peak:8.1,trend:'rising',site:'Left chest / thoracic',activeZone:'CHEST_THORACIC',lateralBias:0.55,
  title:'Acute physical pain — left chest / thoracic guarding',conf:91,
  guide:'Immediate bedside check: assess left chest guarding & IV site; evaluate analgesia response.',
  alert:['Sustained pain spike detected — ICU-BED-04','URGENT: Check Left Chest / Thoracic region & review analgesia order.'],
  facs:[['Brow furrow','AU4',84],['Eye squeeze','AU6/7',79],['Lip grimace','AU9/10',73],['Body agitation','CPOT',64]],
  rass:{score:1,label:'Restless',rows:[['18:54',1],['18:56',1],['18:58',1]]}},
 {id:'ICU-BED-06',detail:'Intermittent grimace with protective guarding of the abdomen on movement; settles partly at rest. Expression otherwise stable.',status:'Mild',level:'mild',score:4.3,peak:4.9,trend:'steady',site:'Abdomen',activeZone:'ABDOMEN',
  title:'Moderate physical pain — abdomen guarding',conf:82,
  guide:'Reassess within 15 minutes; check dressing and analgesia timing.',
  alert:['Elevated pain — ICU-BED-06','Review analgesia timing and abdominal guarding.'],
  facs:[['Brow furrow','AU4',52],['Eye squeeze','AU6/7',44],['Lip grimace','AU9/10',41],['Body agitation','CPOT',38]],
  rass:{score:0,label:'Alert & calm',rows:[['18:54',0],['18:56',1],['18:58',0]]}}
];
