import sys
from readlif.reader import LifFile

lif = LifFile(sys.argv[1])
for i, im in enumerate(lif.image_list):
    sx = im["scale"][0]
    print(f"[{i}] {im['name']}")
    print(f"  dims(x,y,z,t,m)={im['dims']}  channels={im['channels']}")
    print(f"  bit_depth={im['bit_depth']}  px/um={im['scale']}"
          f"  um/px={1/sx if sx else None}")
    print(f"  mosaic_tiles={len(im.get('mosaic_position', []))}")
for el in lif.xml_root.iter("Element"):
    chans = el.findall(".//ChannelDescription")
    if not chans:
        continue
    print(f"\n{el.get('Name')}:")
    for c in chans:
        print(f"  ch LUT={c.get('LUTName')} res={c.get('Resolution')}bit")
    for d in el.findall(".//DimensionDescription"):
        print(f"  dim{d.get('DimID')} n={d.get('NumberOfElements')}"
              f" len={d.get('Length')}{d.get('Unit')}")
