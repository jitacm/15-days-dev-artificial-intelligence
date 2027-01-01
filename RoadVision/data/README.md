# RoadVision · Data guide

[German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html) by Stallkamp, Schlipsing, Salmen and Igel, IJCNN 2011. The [official ERDA archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) supplies Final Training Images, Final Test Images and Final Test GT. No general redistribution licence was verified. Obtain the images directly for educational research and consult the provider's conditions before sharing. No benchmark frames are bundled.

Run `python prepare_data.py` once with internet access. About 349 MiB of ZIPs remain unchanged in data/raw. For offline preparation place the three original GTSRB_Final_*.zip files there. The script reads PPM files, takes the parent class ID for training and joins test annotations by Filename and ClassId. Other annotation fields describe Width, Height and ROI corner coordinates X1, Y1, X2, Y2 in pixels. The full crop including its border is used. Track prefixes group physical signs within class. Seed 42 shuffles sorted track IDs per class, holding about one fifth for validation.

|Class ID|Label|Train|Validation|Test|
|---|---|---:|---:|---:|
|0|20 km/h|180|30|60|
|1|30 km/h|1770|450|720|
|2|50 km/h|1800|450|750|
|3|60 km/h|1140|270|450|
|4|80 km/h|1590|390|660|
|13|Yield|1740|420|720|
|14|Stop|630|150|270|
|17|No entry|900|210|360|
|18|General caution|960|240|390|
|25|Road work|1200|300|480|
|27|Pedestrians|180|60|60|
|38|Keep right|1650|420|690|

The resulting frames.npz contains 22,740 records in three arrays. x holds unsigned 32 × 32 × 3 RGB bytes resized using Pillow BOX. y holds the integer target index in class_names.json order. split uses 0 for training (13,740), 1 for validation (3,390) and 2 for official testing (5,610). For example, original ID 14 maps to y = 6. Training and inference divide bytes by 255. Rare signs have fewer independent tracks. Decorative artwork never enters these arrays.


## Updated cache and split audit

The updated implementation uses Pillow BOX resizing and Unicode arrays `group` and `image_id` in addition to `x`, `y`, and `split`. Each training group is the original class ID plus physical track prefix; the official test annotations do not expose track IDs, so test records use distinct image identifiers. No training or validation group crosses a split. Class counts above are verified against the official archives by the updated script. Old caches must be regenerated. The exact cache SHA-256 and actual counts are recorded in the run summary; reports/split_manifest.csv records every image's source ID, group, and split. Raw images and cache are not redistributed.
