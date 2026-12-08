import json
import sys

fnjson = 'sim.json'

for i in range(len(sys.argv)):
  if sys.argv[i].endswith('.json'):
    fnjson = sys.argv[i]
    # print('reading ', fnjson)

def readconf (fnjson):    
  with open(fnjson,'r') as fp:
    dconf = json.load(fp)
    #print(dconf)
  return dconf

def checkDefVal (d, k, val):
  # check if k is in d, if not, set d[k] = val
  if k not in d: d[k] = val

def ensureDefaults (dconf):
  # make sure (some of the) default values are present so dont have to check for them throughout rest of code
  checkDefVal(dconf,'net',{})
  checkDefVal(dconf, 'verbose', 0)
  checkDefVal(dconf['net'], 'addIntraThalamicConn', 1)
  checkDefVal(dconf['net'], 'addCorticoThalamicConn', 1)
  checkDefVal(dconf['net'], 'addThalamoCorticalConn', 1)
  checkDefVal(dconf['net'], 'corticoThalamicGain', 1.0)
  checkDefVal(dconf['net'], 'thalamoCorticalGain', 2.1111391118965863)
  checkDefVal(dconf['sim'], 'ncelltracerecord', 1)
  checkDefVal(dconf['net'], 'fracHSRMSRLSR', [0.0, 0.0, 1.0])
  checkDefVal(dconf['net'], 'intraThalamicEEGain', 1.0)
  checkDefVal(dconf['net'], 'intraThalamicEIGain', 1.0)
  checkDefVal(dconf['net'], 'intraThalamicIEGain', 1.0)
  checkDefVal(dconf['net'], 'intraThalamicIIGain', 1.0)
  checkDefVal(dconf['net'], 'stimseed', 1)
  checkDefVal(dconf['net'], 'connseed', 1)
  checkDefVal(dconf, 'CochlearThalInput', {})
  checkDefVal(dconf['CochlearThalInput'], 'autoSilence', 0) # automatically creates silence wav file that lasts simulation duration (to activate background cochlear firing)
  checkDefVal(dconf['net'],'EELayerGain', {'1': 1.0, '2': 1.1392556114489, '3': 0.2627680775261009, '4': 0.7953549349740079, '5A': 1.107062263790829, '5B': 0.1873673565713772, '6': 1.2260292755940738})
  checkDefVal(dconf['net'],'EILayerGain', {'1': 0.827750821266419, '2': 0.8309591864633213, '3': 0.2606080713427127, '4': 0.3587959278506161, '5A': 0.9777414771947963, '5B': 1.2194384057226428, '6': 2.661195004653538})
  checkDefVal(dconf['net'],'IELayerGain', {'1': 1.0, '2': 0.8766937284048854, '3': 0.5609281169449685, '4': 1.870729555191084, '5A': 3.566320604507868, '5B': 0.7695785463331726, '6': 3.9278827507598293})
  checkDefVal(dconf['net'],'IILayerGain', {'1': 1.1305254604890966, '2': 1.1428945741399408, '3': 0.2896903197397815, '4': 1.086197796863865, '5A': 0.5982384402236298, '5B': 0.879452953038821, '6': 0.4784462642417754})
  checkDefVal(dconf, 'addIClamp', 0)
  checkDefVal(dconf, 'addNetStim', 0)
  checkDefVal(dconf, 'addRIClamp', 0)  
  checkDefVal(dconf, 'IClamp', {})
  checkDefVal(dconf,' RIClamp', {})
  
dconf = readconf(fnjson) # read the configuration
ensureDefaults(dconf) # ensure some of the default values present

