import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:exif/exif.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:google_mlkit_image_labeling/google_mlkit_image_labeling.dart';
import 'package:path_provider/path_provider.dart';
import 'package:permission_handler/permission_handler.dart';

const root = '/storage/emulated/0';
const sorted = '$root/Pictures/Sorted';
const cats = ['Selfie', 'People', 'Food', 'Places', 'Screenshots', 'Documents', 'Others'];

final themeMode = ValueNotifier(ThemeMode.dark);
const svc = MethodChannel('svc');

const catIcons = <String, IconData>{
  'Selfie': Icons.face_retouching_natural,
  'People': Icons.groups,
  'Food': Icons.restaurant,
  'Places': Icons.landscape,
  'Screenshots': Icons.smartphone,
  'Documents': Icons.description,
  'Others': Icons.folder_open,
};

ThemeData makeTheme(Brightness b) {
  final dark = b == Brightness.dark;
  final cs = ColorScheme.fromSeed(seedColor: const Color(0xFFC9A25F), brightness: b).copyWith(
      surface: dark ? const Color(0xFF0E1513) : const Color(0xFFF6F3EC),
      primary: dark ? const Color(0xFFE3C07F) : const Color(0xFF7A5A1E));
  return ThemeData(
      useMaterial3: true,
      colorScheme: cs,
      scaffoldBackgroundColor: cs.surface,
      filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52), shape: const StadiumBorder())));
}

void main() => runApp(ValueListenableBuilder<ThemeMode>(
    valueListenable: themeMode,
    builder: (_, m, __) => MaterialApp(
        debugShowCheckedModeBanner: false,
        themeMode: m,
        theme: makeTheme(Brightness.light),
        darkTheme: makeTheme(Brightness.dark),
        home: const Home())));

class Home extends StatefulWidget {
  const Home({super.key});
  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  final plan = <String, List<String>>{};
  final skip = <String>{};
  bool busy = false, scanning = false, stop = false, dateWise = false;
  int limit = 30;
  String status = 'Scan dabao. Aapke OK se pehle koi photo move nahi hogi.';

  @override
  void initState() {
    super.initState();
    restore();
  }

  Future<void> restore() async {
    try {
      final cf = await cacheFile;
      if (!await cf.exists()) return;
      final m = jsonDecode(await cf.readAsString()) as Map;
      final tmp = <String, List<String>>{};
      m.forEach((k, v) {
        if (File(k as String).existsSync()) tmp.putIfAbsent(v as String, () => []).add(k);
      });
      if (tmp.isEmpty || busy) return;
      setState(() {
        plan
          ..clear()
          ..addAll(tmp);
        status = 'Pichla scan memory se aaya. Move kar sakte ho ya dobara Scan dabao.';
      });
    } catch (_) {}
  }

  Future<File> get logFile async =>
      File('${(await getApplicationDocumentsDirectory()).path}/undo.json');

  Future<bool> allowed() async {
    await Permission.accessMediaLocation.request();
    if (await Permission.manageExternalStorage.request().isGranted) return true;
    return await Permission.storage.request().isGranted;
  }

  Future<List<File>> findPhotos() async {
    final out = <File>[];
    Future<void> walk(Directory d) async {
      try {
        await for (final e in d.list(followLinks: false)) {
          final name = e.path.split('/').last;
          if (name.startsWith('.') || e.path == sorted) continue;
          if (e is Directory) await walk(e);
          if (e is File && RegExp(r'\.(jpe?g|png|webp)$', caseSensitive: false).hasMatch(name)) {
            out.add(e);
          }
        }
      } catch (_) {}
    }
    for (final f in ['DCIM', 'Pictures', 'Download']) {
      await walk(Directory('$root/$f'));
    }
    final dated = <MapEntry<File, DateTime>>[];
    for (final f in out) {
      try {
        dated.add(MapEntry(f, f.lastModifiedSync()));
      } catch (_) {}
    }
    dated.sort((a, b) => b.value.compareTo(a.value));
    return dated.map((e) => e.key).take(limit == 0 ? dated.length : limit).toList();
  }

  // Photo ko chhota (640px) karke temp file banata hai, taaki AI tez chale
  Future<(File, int, int)> small(File f, int i) async {
    final buf = await ui.ImmutableBuffer.fromFilePath(f.path);
    final desc = await ui.ImageDescriptor.encoded(buf);
    final w = desc.width, h = desc.height;
    if (w <= 640 && h <= 640) {
      desc.dispose();
      buf.dispose();
      return (f, w, h);
    }
    final codec = await desc.instantiateCodec(
        targetWidth: w >= h ? 640 : null, targetHeight: h > w ? 640 : null);
    final frame = await codec.getNextFrame();
    final img = frame.image;
    final data = await img.toByteData(format: ui.ImageByteFormat.png);
    final sw = img.width, sh = img.height;
    img.dispose();
    codec.dispose();
    desc.dispose();
    buf.dispose();
    final tmp = await getTemporaryDirectory();
    final out = File('${tmp.path}/s${i % 2}.png');
    await out.writeAsBytes(data!.buffer.asUint8List(), flush: true);
    return (out, sw, sh);
  }

  Future<String> classify(File f, int i, ImageLabeler labeler, FaceDetector faces) async {
    if (f.path.toLowerCase().contains('screenshot')) return 'Screenshots';
    final (sf, sw, sh) = await small(f, i);
    final input = InputImage.fromFilePath(sf.path);
    final found = await faces.processImage(input);
    if (found.isNotEmpty) {
      final area = sw * sh;
      final big = found.any((x) => x.boundingBox.width * x.boundingBox.height > area * 0.08);
      return big && found.length <= 3 ? 'Selfie' : 'People';
    }
    final labels = (await labeler.processImage(input)).map((l) => l.label.toLowerCase()).toSet();
    bool has(List<String> w) => w.any(labels.contains);
    if (has(['food', 'cuisine', 'fruit', 'vegetable', 'bread', 'cake', 'meal', 'juice'])) return 'Food';
    if (has(['paper', 'receipt', 'menu', 'document'])) return 'Documents';
    final head = await f.openRead(0, 65536).expand((x) => x).toList();
    final tags = await readExifFromBytes(Uint8List.fromList(head));
    if (tags.containsKey('GPS GPSLatitude') ||
        has(['mountain', 'beach', 'sky', 'building', 'river', 'lake', 'skyline', 'forest'])) {
      return 'Places';
    }
    return 'Others';
  }

  Future<File> get cacheFile async =>
      File('${(await getApplicationDocumentsDirectory()).path}/scan_cache.json');

  ImageLabeler newLabeler() =>
      ImageLabeler(options: ImageLabelerOptions(confidenceThreshold: 0.6));

  Future<void> scan() async {
    if (!await allowed()) {
      setState(() => status = 'Permission chahiye: "All files access" ON karke dobara Scan dabao.');
      return;
    }
    setState(() {
      busy = true;
      scanning = true;
      stop = false;
      plan.clear();
      skip.clear();
      status = 'Photos dhundh raha hai...';
    });
    try {
      await Permission.notification.request();
      await svc.invokeMethod('start');
    } catch (_) {}
    var labeler = newLabeler();
    var faces = FaceDetector(options: FaceDetectorOptions());
    final cf = await cacheFile;
    final cache = <String, String>{};
    try {
      if (await cf.exists()) {
        (jsonDecode(await cf.readAsString()) as Map).forEach((k, v) => cache[k as String] = v as String);
      }
    } catch (_) {}
    var done = 0, total = 0, fresh = 0;
    try {
      final files = await findPhotos();
      total = files.length;
      for (var i = 0; i < files.length; i++) {
        if (stop) break;
        if (i % 3 == 0) setState(() => status = 'Check ho rahi hai ${i + 1} / $total  (Stop se rok sakte ho)');
        final path = files[i].path;
        try {
          var c = cache[path];
          if (c == null) {
            try {
              c = await classify(files[i], i, labeler, faces).timeout(const Duration(seconds: 15));
            } on TimeoutException {
              c = 'Others';
              final ol = labeler, of = faces;
              labeler = newLabeler();
              faces = FaceDetector(options: FaceDetectorOptions());
              ol.close().catchError((_) {});
              of.close().catchError((_) {});
            }
            cache[path] = c;
            fresh++;
            if (fresh % 40 == 0) await cf.writeAsString(jsonEncode(cache));
            if (fresh % 250 == 0) {
              await labeler.close();
              await faces.close();
              labeler = newLabeler();
              faces = FaceDetector(options: FaceDetectorOptions());
            }
          }
          plan.putIfAbsent(c, () => []).add(path);
        } catch (_) {}
        done = i + 1;
      }
    } finally {
      try {
        await cf.writeAsString(jsonEncode(cache));
      } catch (_) {}
      try {
        await svc.invokeMethod('stop');
      } catch (_) {}
      await labeler.close();
      await faces.close();
      setState(() {
        busy = false;
        scanning = false;
        status = total == 0
            ? 'Koi photo nahi mili.'
            : '$done / $total photos check hui. Folder kholke dekho, galat photo par tap karke hatao, phir Move dabao.';
      });
    }
  }

  Future<void> rescan(List<String> paths) =>
      const MethodChannel('scan').invokeMethod('scan', paths);

  Future<void> move() async {
    setState(() => busy = true);
    final log = await logFile;
    final done = <dynamic>[];
    if (await log.exists()) done.addAll(jsonDecode(await log.readAsString()));
    final changed = <String>[];
    var ok = 0, fail = 0;
    for (final c in cats) {
      for (final from in plan[c] ?? <String>[]) {
        if (skip.contains(from)) continue;
        try {
          var dir = '$sorted/$c';
          if (dateWise) {
            final d = File(from).lastModifiedSync();
            dir = '$dir/${d.year}-${d.month.toString().padLeft(2, '0')}';
          }
          await Directory(dir).create(recursive: true);
          final name = from.split('/').last;
          var to = '$dir/$name';
          for (var n = 1; File(to).existsSync(); n++) {
            to = '$dir/${n}_$name';
          }
          await File(from).rename(to);
          done.add([from, to]);
          await log.writeAsString(jsonEncode(done));
          changed.addAll([from, to]);
          ok++;
        } catch (_) {
          fail++;
        }
      }
    }
    await rescan(changed);
    setState(() {
      busy = false;
      plan.clear();
      status = '$ok photos move hui${fail > 0 ? ', $fail nahi ho payi' : ''}. Folder: Pictures/Sorted';
    });
  }

  Future<void> undo() async {
    final log = await logFile;
    if (!await log.exists()) {
      setState(() => status = 'Undo karne ke liye kuch nahi hai.');
      return;
    }
    setState(() => busy = true);
    final left = <dynamic>[];
    final changed = <String>[];
    for (final m in (jsonDecode(await log.readAsString()) as List).reversed) {
      try {
        if (File(m[0]).existsSync()) throw Exception('exists');
        await File(m[1]).rename(m[0]);
        changed.addAll([m[0] as String, m[1] as String]);
      } catch (_) {
        left.insert(0, m);
      }
    }
    await log.writeAsString(jsonEncode(left));
    await rescan(changed);
    setState(() {
      busy = false;
      status = '${changed.length ~/ 2} photos wapas apni jagah par.';
    });
  }

  int get activeCount => plan.values.fold(0, (a, l) => a + l.where((p) => !skip.contains(p)).length);

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final dark = cs.brightness == Brightness.dark;
    final tile = dark ? const Color(0xFF17211E) : Colors.white;
    final tt = Theme.of(context).textTheme;
    return Scaffold(
      body: SafeArea(
        child: Column(children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 12, 8, 0),
            child: Row(children: [
              Expanded(
                  child: Text('Photo Sorter',
                      style: tt.headlineMedium?.copyWith(fontWeight: FontWeight.w700, color: cs.primary))),
              IconButton(
                  tooltip: 'Scan memory saaf karo',
                  onPressed: busy
                      ? null
                      : () async {
                          final f = await cacheFile;
                          if (await f.exists()) await f.delete();
                          setState(() => status = 'Purana scan memory saaf. Agla scan shuru se hoga.');
                        },
                  icon: const Icon(Icons.cleaning_services_outlined)),
              IconButton(tooltip: 'Undo', onPressed: busy ? null : undo, icon: const Icon(Icons.undo)),
              IconButton(
                  tooltip: 'Theme',
                  onPressed: () => themeMode.value = dark ? ThemeMode.light : ThemeMode.dark,
                  icon: Icon(dark ? Icons.light_mode : Icons.dark_mode)),
            ]),
          ),
          if (busy)
            const Padding(padding: EdgeInsets.symmetric(horizontal: 20), child: LinearProgressIndicator()),
          Container(
            width: double.infinity,
            margin: const EdgeInsets.fromLTRB(20, 12, 20, 8),
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(color: tile, borderRadius: BorderRadius.circular(20)),
            child: Text(status),
          ),
          Padding(
              padding: const EdgeInsets.symmetric(horizontal: 20),
              child: Align(
                  alignment: Alignment.centerLeft,
                  child: Wrap(spacing: 8, children: [
                    for (final (v, t) in [(30, 'Nayi 30'), (200, 'Nayi 200'), (0, 'Sabhi')])
                      ChoiceChip(
                          label: Text(t),
                          selected: limit == v,
                          onSelected: busy ? null : (_) => setState(() => limit = v)),
                  ]))),
          SwitchListTile(
              contentPadding: const EdgeInsets.symmetric(horizontal: 20),
              dense: true,
              title: const Text('Mahine ke hisaab se sub-folder'),
              value: dateWise,
              onChanged: busy ? null : (v) => setState(() => dateWise = v)),
          Expanded(
              child: plan.isEmpty
                  ? Center(
                      child: Column(mainAxisSize: MainAxisSize.min, children: [
                      Icon(Icons.photo_library_outlined, size: 56, color: cs.primary.withOpacity(0.6)),
                      const SizedBox(height: 12),
                      const Text('Scan dabao, folders yahan dikhenge'),
                    ]))
                  : GridView.count(
                      crossAxisCount: 2,
                      padding: const EdgeInsets.all(20),
                      mainAxisSpacing: 12,
                      crossAxisSpacing: 12,
                      childAspectRatio: 1.3,
                      children: [
                        for (final c in cats)
                          if (plan[c] != null)
                            Material(
                                color: tile,
                                borderRadius: BorderRadius.circular(20),
                                child: InkWell(
                                    borderRadius: BorderRadius.circular(20),
                                    onTap: busy
                                        ? null
                                        : () async {
                                            await Navigator.push(context,
                                                MaterialPageRoute(builder: (_) => Preview(c, plan[c]!, skip)));
                                            setState(() {});
                                          },
                                    child: Padding(
                                        padding: const EdgeInsets.all(16),
                                        child: Column(
                                            crossAxisAlignment: CrossAxisAlignment.start,
                                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                            children: [
                                              Icon(catIcons[c], color: cs.primary),
                                              Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                                                Text('${plan[c]!.where((p) => !skip.contains(p)).length}',
                                                    style: tt.headlineMedium?.copyWith(fontWeight: FontWeight.w700)),
                                                Text(c),
                                              ]),
                                            ])))),
                      ])),
          Padding(
              padding: const EdgeInsets.fromLTRB(20, 4, 20, 16),
              child: Row(children: [
                Expanded(
                    child: scanning
                        ? FilledButton.tonal(onPressed: () => stop = true, child: const Text('Stop'))
                        : FilledButton.tonal(onPressed: busy ? null : scan, child: const Text('Scan'))),
                const SizedBox(width: 12),
                Expanded(
                    child: FilledButton(
                        onPressed: busy || plan.isEmpty
                            ? null
                            : () async {
                                final ok = await showDialog<bool>(
                                    context: context,
                                    builder: (d) => AlertDialog(
                                          title: const Text('Photos move karein?'),
                                          content: Text(
                                              '$activeCount photos Pictures/Sorted mein jayengi. Undo se wapas aa sakti hain.'),
                                          actions: [
                                            TextButton(
                                                onPressed: () => Navigator.pop(d, false),
                                                child: const Text('Nahi')),
                                            FilledButton(
                                                onPressed: () => Navigator.pop(d, true),
                                                child: const Text('Haan, move karo')),
                                          ],
                                        ));
                                if (ok == true) move();
                              },
                        child: const Text('Move'))),
              ])),
        ]),
      ),
    );
  }
}

class Preview extends StatefulWidget {
  const Preview(this.title, this.paths, this.skip, {super.key});
  final String title;
  final List<String> paths;
  final Set<String> skip;
  @override
  State<Preview> createState() => _PreviewState();
}

class _PreviewState extends State<Preview> {
  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final allOn = widget.paths.every((p) => !widget.skip.contains(p));
    return Scaffold(
      appBar: AppBar(title: Text(widget.title), actions: [
        TextButton(
            onPressed: () => setState(() =>
                allOn ? widget.skip.addAll(widget.paths) : widget.skip.removeAll(widget.paths)),
            child: Text(allOn ? 'Sab hatao' : 'Sab chuno')),
      ]),
      body: GridView.builder(
          padding: const EdgeInsets.all(8),
          gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
              crossAxisCount: 3, mainAxisSpacing: 6, crossAxisSpacing: 6),
          itemCount: widget.paths.length,
          itemBuilder: (_, i) {
            final p = widget.paths[i];
            final off = widget.skip.contains(p);
            return GestureDetector(
                onTap: () => setState(() => off ? widget.skip.remove(p) : widget.skip.add(p)),
                onLongPress: () => showDialog(
                    context: context,
                    builder: (_) => Dialog(
                        child: InteractiveViewer(child: Image.file(File(p), cacheWidth: 1600)))),
                child: ClipRRect(
                    borderRadius: BorderRadius.circular(12),
                    child: Stack(fit: StackFit.expand, children: [
                      Opacity(
                          opacity: off ? 0.25 : 1,
                          child: Image.file(File(p), fit: BoxFit.cover, cacheWidth: 300)),
                      Positioned(
                          top: 6,
                          right: 6,
                          child: Icon(off ? Icons.cancel : Icons.check_circle,
                              color: off ? Colors.redAccent : cs.primary, size: 22)),
                    ])));
          }),
    );
  }
}
