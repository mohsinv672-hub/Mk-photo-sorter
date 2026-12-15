import 'dart:convert';
import 'dart:io';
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

void main() => runApp(MaterialApp(
    debugShowCheckedModeBanner: false,
    theme: ThemeData(colorSchemeSeed: const Color(0xFF00695C)),
    darkTheme: ThemeData(colorSchemeSeed: const Color(0xFF00695C), brightness: Brightness.dark),
    home: const Home()));

class Home extends StatefulWidget {
  const Home({super.key});
  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  final plan = <String, List<String>>{};
  final skip = <String>{};
  bool busy = false, testMode = true;
  String status = 'Scan dabao. Aapke OK se pehle koi photo move nahi hogi.';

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
    return dated.map((e) => e.key).take(testMode ? 30 : dated.length).toList();
  }

  Future<String> classify(File f, ImageLabeler labeler, FaceDetector faces) async {
    if (f.path.toLowerCase().contains('screenshot')) return 'Screenshots';
    final input = InputImage.fromFilePath(f.path);
    final found = await faces.processImage(input);
    if (found.isNotEmpty) {
      final buf = await ui.ImmutableBuffer.fromFilePath(f.path);
      final info = await ui.ImageDescriptor.encoded(buf);
      final area = info.width * info.height;
      info.dispose();
      buf.dispose();
      final big = found.any((x) => x.boundingBox.width * x.boundingBox.height > area * 0.08);
      return big && found.length <= 3 ? 'Selfie' : 'People';
    }
    final labels = (await labeler.processImage(input)).map((l) => l.label.toLowerCase()).toSet();
    bool has(List<String> w) => w.any(labels.contains);
    if (has(['food', 'cuisine', 'fruit', 'vegetable', 'bread', 'cake', 'meal', 'juice'])) return 'Food';
    if (has(['paper', 'receipt', 'menu', 'document'])) return 'Documents';
    final tags = await readExifFromBytes(await f.readAsBytes());
    if (tags.containsKey('GPS GPSLatitude') ||
        has(['mountain', 'beach', 'sky', 'building', 'river', 'lake', 'skyline', 'forest'])) {
      return 'Places';
    }
    return 'Others';
  }

  Future<void> scan() async {
    if (!await allowed()) {
      setState(() => status = 'Permission chahiye: "All files access" ON karke dobara Scan dabao.');
      return;
    }
    setState(() {
      busy = true;
      plan.clear();
      skip.clear();
    });
    final labeler = ImageLabeler(options: ImageLabelerOptions(confidenceThreshold: 0.6));
    final faces = FaceDetector(options: FaceDetectorOptions());
    try {
      final files = await findPhotos();
      for (var i = 0; i < files.length; i++) {
        setState(() => status = 'Check ho rahi hai ${i + 1} / ${files.length}');
        try {
          final c = await classify(files[i], labeler, faces);
          plan.putIfAbsent(c, () => []).add(files[i].path);
        } catch (_) {}
      }
      status = files.isEmpty
          ? 'Koi photo nahi mili.'
          : 'Folder kholke dekho. Galat photo par tap karke hatao, phir Move dabao.';
    } finally {
      await labeler.close();
      await faces.close();
      setState(() => busy = false);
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
          await Directory('$sorted/$c').create(recursive: true);
          final name = from.split('/').last;
          var to = '$sorted/$c/$name';
          for (var n = 1; File(to).existsSync(); n++) {
            to = '$sorted/$c/${n}_$name';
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

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Photo Sorter'), actions: [
          TextButton(onPressed: busy ? null : undo, child: const Text('Undo'))
        ]),
        body: Column(children: [
          if (busy) const LinearProgressIndicator(),
          Padding(padding: const EdgeInsets.all(16), child: Text(status)),
          SwitchListTile(
              title: const Text('Test mode (sirf nayi 30 photos)'),
              value: testMode,
              onChanged: busy ? null : (v) => setState(() => testMode = v)),
          Expanded(
              child: ListView(children: [
            if (!busy)
              for (final c in cats)
                if (plan[c] != null)
                  ListTile(
                      leading: const Icon(Icons.folder),
                      title: Text(c),
                      trailing: Text('${plan[c]!.where((p) => !skip.contains(p)).length}'),
                      onTap: () async {
                        await Navigator.push(context,
                            MaterialPageRoute(builder: (_) => Preview(c, plan[c]!, skip)));
                        setState(() {});
                      }),
          ])),
          SafeArea(
              child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Row(children: [
                    Expanded(child: FilledButton.tonal(onPressed: busy ? null : scan, child: const Text('Scan'))),
                    const SizedBox(width: 12),
                    Expanded(child: FilledButton(onPressed: busy || plan.isEmpty ? null : move, child: const Text('Move'))),
                  ]))),
        ]),
      );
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
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: Text(widget.title)),
        body: GridView.builder(
            gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
                crossAxisCount: 3, mainAxisSpacing: 2, crossAxisSpacing: 2),
            itemCount: widget.paths.length,
            itemBuilder: (_, i) {
              final p = widget.paths[i];
              final off = widget.skip.contains(p);
              return GestureDetector(
                  onTap: () => setState(() => off ? widget.skip.remove(p) : widget.skip.add(p)),
                  child: Stack(fit: StackFit.expand, children: [
                    Opacity(
                        opacity: off ? 0.25 : 1,
                        child: Image.file(File(p), fit: BoxFit.cover, cacheWidth: 300)),
                    if (off) const Icon(Icons.block, size: 40),
                  ]));
            }),
      );
}
