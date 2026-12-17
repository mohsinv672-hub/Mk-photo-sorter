import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:exif/exif.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:google_mlkit_image_labeling/google_mlkit_image_labeling.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';
import 'package:path_provider/path_provider.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:permission_handler/permission_handler.dart';

const root = '/storage/emulated/0';
const sorted = '$root/Pictures/Sorted';
const cats = ['Me', 'Wife', 'Couple', 'Selfie', 'People', 'Food', 'Places', 'Screenshots', 'Documents', 'Forwards', 'Body', 'Blurry', 'Duplicates', 'Others'];

final themeMode = ValueNotifier(ThemeMode.dark);
const svc = MethodChannel('svc');

const catIcons = <String, IconData>{
  'Me': Icons.person,
  'Wife': Icons.person_2,
  'Couple': Icons.favorite,
  'Selfie': Icons.face_retouching_natural,
  'People': Icons.groups,
  'Food': Icons.restaurant,
  'Places': Icons.landscape,
  'Screenshots': Icons.smartphone,
  'Documents': Icons.description,
  'Forwards': Icons.forward_to_inbox,
  'Body': Icons.healing,
  'Blurry': Icons.blur_on,
  'Duplicates': Icons.copy_all,
  'Others': Icons.folder_open,
};

final themeIdx = ValueNotifier(0);
const linkCh = MethodChannel('link');

// (naam, seed, dark primary, light primary, dark background)
const palettes = <(String, Color, Color, Color, Color)>[
  ('Gold', Color(0xFFC9A25F), Color(0xFFE3C07F), Color(0xFF7A5A1E), Color(0xFF0E1513)),
  ('Emerald', Color(0xFF2E9E78), Color(0xFF6FD3AC), Color(0xFF0B6B4B), Color(0xFF0B1512)),
  ('Ocean', Color(0xFF2F80C4), Color(0xFF7FBFF0), Color(0xFF0F5C94), Color(0xFF0B121A)),
  ('Rose', Color(0xFFC2547A), Color(0xFFF0A0BB), Color(0xFF9A2F55), Color(0xFF1A0F13)),
  ('Violet', Color(0xFF7C5CC4), Color(0xFFBBA3F0), Color(0xFF55329E), Color(0xFF120F1A)),
];

ThemeData makeTheme(Brightness b, int idx) {
  final dark = b == Brightness.dark;
  final p = palettes[idx];
  final cs = ColorScheme.fromSeed(seedColor: p.$2, brightness: b).copyWith(
      surface: dark ? p.$5 : const Color(0xFFF6F3EC), primary: dark ? p.$3 : p.$4);
  return ThemeData(
      useMaterial3: true,
      colorScheme: cs,
      scaffoldBackgroundColor: cs.surface,
      filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52), shape: const StadiumBorder())));
}

void main() => runApp(AnimatedBuilder(
    animation: Listenable.merge([themeMode, themeIdx]),
    builder: (_, __) => MaterialApp(
        debugShowCheckedModeBanner: false,
        themeMode: themeMode.value,
        theme: makeTheme(Brightness.light, themeIdx.value),
        darkTheme: makeTheme(Brightness.dark, themeIdx.value),
        home: const Home())));

class FaceId {
  FaceId(this.itp, this.n);
  final Interpreter itp;
  final int n;
  final refs = <String, List<List<double>>>{'Me': [], 'Wife': []};

  static Future<FaceId> load() async {
    final data = await rootBundle.load('assets/mobile_face_net.tflite');
    final itp = Interpreter.fromBuffer(data.buffer.asUint8List());
    return FaceId(itp, itp.getOutputTensor(0).shape.last);
  }

  // box = chehre ka dabba (chhoti image ke hisaab se), smallW = chhoti image ki width
  Future<List<double>?> embed(File f, Rect box, int smallW) async {
    final buf = await ui.ImmutableBuffer.fromFilePath(f.path);
    final desc = await ui.ImageDescriptor.encoded(buf);
    final w0 = desc.width, h0 = desc.height;
    final shrink = (w0 >= h0 ? w0 : h0) > 1280;
    final codec = await desc.instantiateCodec(
        targetWidth: shrink && w0 >= h0 ? 1280 : null, targetHeight: shrink && h0 > w0 ? 1280 : null);
    final frame = await codec.getNextFrame();
    final img = frame.image;
    final w = img.width, h = img.height;
    final bd = await img.toByteData(format: ui.ImageByteFormat.rawRgba);
    img.dispose();
    codec.dispose();
    desc.dispose();
    buf.dispose();
    if (bd == null) return null;
    final px = bd.buffer.asUint8List();
    final k = w / smallW;
    final cx = (box.left + box.width / 2) * k, cy = (box.top + box.height / 2) * k;
    final side = (box.width > box.height ? box.width : box.height) * k * 1.1;
    final x0 = cx - side / 2, y0 = cy - side / 2;
    final input = [
      List.generate(112, (y) => List.generate(112, (x) {
            final acc = [0.0, 0.0, 0.0];
            for (final dy in [0.25, 0.75]) {
              for (final dx in [0.25, 0.75]) {
                final sx = (x0 + (x + dx) * side / 112).clamp(0, w - 1).toInt();
                final sy = (y0 + (y + dy) * side / 112).clamp(0, h - 1).toInt();
                final o = (sy * w + sx) * 4;
                for (var c = 0; c < 3; c++) {
                  acc[c] += px[o + c];
                }
              }
            }
            return [for (final a in acc) (a / 4 - 127.5) / 128];
          }))
    ];
    final out = [List.filled(n, 0.0)];
    itp.run(input, out);
    final v = List<double>.from(out[0]);
    var norm = 0.0;
    for (final e in v) {
      norm += e * e;
    }
    norm = norm == 0 ? 1 : math.sqrt(norm);
    return [for (final e in v) e / norm];
  }

  String who(List<double> e, double thr) {
    double best(String k) => refs[k]!.fold(-1.0, (m, r) {
          var d = 0.0;
          for (var i = 0; i < e.length; i++) {
            d += e[i] * r[i];
          }
          return d > m ? d : m;
        });
    final a = best('Me'), b = best('Wife');
    if (a >= thr && a - b >= 0.05) return 'Me';
    if (b >= thr && b - a >= 0.05) return 'Wife';
    return '';
  }
}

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
  double thr = 0.6;
  FaceId? fid;
  final offCats = <String>{};
  int lastBlur = -1;
  String lastHash = '';
  String status = 'Scan dabao. Aapke OK se pehle koi photo move nahi hogi.';

  @override
  void initState() {
    super.initState();
    loadSettings();
    restore();
  }

  Future<void> restore() async {
    try {
      final cf = await cacheFile;
      if (!await cf.exists()) return;
      final m = jsonDecode(await cf.readAsString()) as Map;
      final tmp = <String, List<String>>{};
      m.forEach((k, v) {
        if (File(k as String).existsSync()) tmp.putIfAbsent((v as String).split('|').first, () => []).add(k);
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

  // Photo ko chhota (640px) karta hai, saath mein blur score aur duplicate-hash nikalta hai
  void stats(Uint8List px, int w, int h) {
    final g = Uint8List(w * h);
    for (var i = 0, j = 0; i < g.length; i++, j += 4) {
      g[i] = (px[j] * 77 + px[j + 1] * 150 + px[j + 2] * 29) >> 8;
    }
    var s1 = 0, s2 = 0, n = 0;
    for (var y = 1; y < h - 1; y++) {
      for (var x = 1; x < w - 1; x++) {
        final c = y * w + x;
        final l = 4 * g[c] - g[c - 1] - g[c + 1] - g[c - w] - g[c + w];
        s1 += l;
        s2 += l * l;
        n++;
      }
    }
    lastBlur = n == 0 ? -1 : (s2 / n - (s1 / n) * (s1 / n)).round();
    int cell(int cx, int cy) {
      var sum = 0, k = 0;
      final x0 = cx * w ~/ 9, x1 = (cx + 1) * w ~/ 9, y0 = cy * h ~/ 8, y1 = (cy + 1) * h ~/ 8;
      for (var y = y0; y < y1; y += 3) {
        for (var x = x0; x < x1; x += 3) {
          sum += g[y * w + x];
          k++;
        }
      }
      return k == 0 ? 0 : sum ~/ k;
    }

    var hi = 0, lo = 0;
    for (var y = 0; y < 8; y++) {
      var prev = cell(0, y);
      for (var x = 1; x < 9; x++) {
        final cur = cell(x, y);
        final bit = prev < cur ? 1 : 0;
        if (y < 4) {
          hi = (hi << 1) | bit;
        } else {
          lo = (lo << 1) | bit;
        }
        prev = cur;
      }
    }
    lastHash = '${hi.toRadixString(16)}.${lo.toRadixString(16)}';
  }

  Future<(File, int, int)> small(File f, int i) async {
    final buf = await ui.ImmutableBuffer.fromFilePath(f.path);
    final desc = await ui.ImageDescriptor.encoded(buf);
    final w0 = desc.width, h0 = desc.height;
    final shrink = (w0 >= h0 ? w0 : h0) > 640;
    final codec = await desc.instantiateCodec(
        targetWidth: shrink && w0 >= h0 ? 640 : null, targetHeight: shrink && h0 > w0 ? 640 : null);
    final frame = await codec.getNextFrame();
    final img = frame.image;
    final sw = img.width, sh = img.height;
    final raw = await img.toByteData(format: ui.ImageByteFormat.rawRgba);
    final png = shrink ? await img.toByteData(format: ui.ImageByteFormat.png) : null;
    img.dispose();
    codec.dispose();
    desc.dispose();
    buf.dispose();
    if (raw != null) stats(raw.buffer.asUint8List(), sw, sh);
    if (!shrink) return (f, sw, sh);
    final tmp = await getTemporaryDirectory();
    final out = File('${tmp.path}/s${i % 2}.png');
    await out.writeAsBytes(png!.buffer.asUint8List(), flush: true);
    return (out, sw, sh);
  }

  int pop(int v) {
    var c = 0;
    while (v != 0) {
      v &= v - 1;
      c++;
    }
    return c;
  }

  // Ek jaisi photos: sabse sharp wali apni jagah, baaki 'Duplicates' mein
  void markDuplicates(Map<String, String> cache) {
    final items = <(String, int, int, int)>[];
    plan.forEach((c, l) {
      if (c == 'Screenshots') return;
      for (final p in l) {
        final parts = (cache[p] ?? '').split('|');
        if (parts.length < 3 || !parts[2].contains('.')) continue;
        final hp = parts[2].split('.');
        items.add((p, int.parse(hp[0], radix: 16), int.parse(hp[1], radix: 16), int.tryParse(parts[1]) ?? 0));
      }
    });
    final parent = List.generate(items.length, (i) => i);
    int find(int x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    }

    final buckets = List.generate(4, (_) => <int, List<int>>{});
    for (var i = 0; i < items.length; i++) {
      final hi = items[i].$2, lo = items[i].$3;
      final chunks = [hi >> 16, hi & 0xFFFF, lo >> 16, lo & 0xFFFF];
      for (var k = 0; k < 4; k++) {
        final b = buckets[k].putIfAbsent(chunks[k], () => []);
        for (final j in b) {
          if (pop(hi ^ items[j].$2) + pop(lo ^ items[j].$3) <= 3) parent[find(i)] = find(j);
        }
        b.add(i);
      }
    }
    final groups = <int, List<int>>{};
    for (var i = 0; i < items.length; i++) {
      groups.putIfAbsent(find(i), () => []).add(i);
    }
    for (final g in groups.values) {
      if (g.length < 2) continue;
      g.sort((x, y) => items[y].$4.compareTo(items[x].$4));
      for (final i in g.skip(1)) {
        final p = items[i].$1;
        for (final l in plan.values) {
          l.remove(p);
        }
        plan.putIfAbsent('Duplicates', () => []).add(p);
        cache[p] = 'Duplicates|${(cache[p] ?? '').split('|').skip(1).join('|')}';
      }
    }
    plan.removeWhere((k, v) => v.isEmpty);
  }

  Future<void> reassign(String p, String from, String to) async {
    if (from == to) return;
    plan[from]?.remove(p);
    plan.putIfAbsent(to, () => []).add(p);
    skip.remove(p);
    try {
      final cf = await cacheFile;
      final m = (await cf.exists() ? jsonDecode(await cf.readAsString()) : {}) as Map;
      final old = (m[p] as String?) ?? '';
      final i = old.indexOf('|');
      m[p] = '$to${i < 0 ? '||' : old.substring(i)}';
      await cf.writeAsString(jsonEncode(m));
    } catch (_) {}
    if (mounted) setState(() {});
  }

  Future<void> saveSettings() async {
    try {
      final d = await getApplicationDocumentsDirectory();
      await File('${d.path}/settings.json').writeAsString(jsonEncode({
        'limit': limit,
        'dateWise': dateWise,
        'thr': thr,
        'mode': themeMode.value.name,
        'theme': themeIdx.value
      }));
    } catch (_) {}
  }

  Future<void> loadSettings() async {
    try {
      final d = await getApplicationDocumentsDirectory();
      final f = File('${d.path}/settings.json');
      if (!await f.exists()) return;
      final m = jsonDecode(await f.readAsString()) as Map;
      themeMode.value = ThemeMode.values.firstWhere((e) => e.name == m['mode'], orElse: () => ThemeMode.dark);
      themeIdx.value = ((m['theme'] as num?)?.toInt() ?? 0).clamp(0, palettes.length - 1).toInt();
      setState(() {
        limit = (m['limit'] as num?)?.toInt() ?? 30;
        dateWise = m['dateWise'] == true;
        thr = (m['thr'] as num?)?.toDouble() ?? 0.6;
      });
    } catch (_) {}
  }

  Future<void> enroll(FaceDetector det) async {
    fid = null;
    try {
      final f = await FaceId.load();
      final tmp = await getTemporaryDirectory();
      Future<(File, int, List<Face>)> look(String name) async {
        final data = await rootBundle.load('assets/$name');
        final file = File('${tmp.path}/enroll_$name');
        await file.writeAsBytes(data.buffer.asUint8List(), flush: true);
        final (sf, sw, _) = await small(file, 7);
        final found = (await det.processImage(InputImage.fromFilePath(sf.path)))
            .where((x) => x.boundingBox.width > sw * 0.06)
            .toList()
          ..sort((p, q) => p.boundingBox.left.compareTo(q.boundingBox.left));
        return (file, sw, found);
      }

      Face biggest(List<Face> l) => l.reduce((p, q) =>
          p.boundingBox.width * p.boundingBox.height >= q.boundingBox.width * q.boundingBox.height ? p : q);
      Future<void> add(String who, (File, int, List<Face>) r, Face face) async {
        final e = await f.embed(r.$1, face.boundingBox, r.$2);
        if (e != null) f.refs[who]!.add(e);
      }

      final me = await look('me.jpg');
      if (me.$3.isNotEmpty) await add('Me', me, biggest(me.$3));
      final wife = await look('wife.jpg');
      if (wife.$3.isNotEmpty) await add('Wife', wife, biggest(wife.$3));
      final cp = await look('couple.jpg');
      if (cp.$3.length >= 2) {
        await add('Me', cp, cp.$3.first);
        await add('Wife', cp, cp.$3.last);
      }
      if (f.refs['Me']!.isNotEmpty && f.refs['Wife']!.isNotEmpty) {
        fid = f;
      } else {
        f.itp.close();
      }
    } catch (_) {
      fid = null;
    }
  }

  Future<String> classify(
      File f, int i, ImageLabeler labeler, FaceDetector faces, TextRecognizer ocr) async {
    lastBlur = -1;
    lastHash = '';
    if (f.path.toLowerCase().contains('screenshot')) return 'Screenshots';
    final (sf, sw, sh) = await small(f, i);
    final input = InputImage.fromFilePath(sf.path);
    final found = await faces.processImage(input);
    final sig = found.where((x) => x.boundingBox.width > sw * 0.06).toList()
      ..sort((p, q) => p.boundingBox.left.compareTo(q.boundingBox.left));
    final id = fid;
    if (id != null && sig.isNotEmpty && sig.length <= 2) {
      final names = <String>[];
      for (final x in sig) {
        final e = await id.embed(f, x.boundingBox, sw);
        names.add(e == null ? '' : id.who(e, thr));
      }
      if (sig.length == 1 && names[0].isNotEmpty) return names[0];
      if (sig.length == 2 && names.contains('Me') && names.contains('Wife')) return 'Couple';
    }
    // Camera ki info nahi = poster / forward / edited image
    final head = await f.openRead(0, 65536).expand((x) => x).toList();
    final tags = await readExifFromBytes(Uint8List.fromList(head));
    if (!tags.containsKey('Image Make') && !tags.containsKey('Image Model')) return 'Forwards';
    if (lastBlur >= 0 && lastBlur < 40) return 'Blurry';
    if (found.isNotEmpty) {
      final area = sw * sh;
      final big = found.any((x) => x.boundingBox.width * x.boundingBox.height > area * 0.08);
      return big && found.length <= 3 ? 'Selfie' : 'People';
    }
    final text = await ocr.processImage(input);
    if (text.text.replaceAll(RegExp(r'\s'), '').length > 40) return 'Documents';
    final conf = {
      for (final l in await labeler.processImage(input)) l.label.toLowerCase(): l.confidence
    };
    double best(List<String> w) => w.map((x) => conf[x] ?? 0.0).fold(0.0, (p, q) => p > q ? p : q);
    final body = best(['skin', 'arm', 'hand', 'finger', 'leg', 'joint', 'flesh', 'muscle', 'wound',
      'neck', 'foot', 'toe', 'elbow', 'knee', 'nail', 'thigh', 'shoulder', 'wrist', 'barefoot']);
    final food = best(['food', 'cuisine', 'fruit', 'vegetable', 'bread', 'cake', 'meal', 'juice', 'dish']);
    if (body > 0 && body >= food) return 'Body';
    if (food > 0) return 'Food';
    if (best(['paper', 'receipt', 'menu', 'document']) > 0) return 'Documents';
    if (best(['mountain', 'beach', 'sky', 'building', 'river', 'lake', 'skyline', 'forest', 'cloud',
      'sea', 'water', 'tree', 'landscape', 'sunset', 'bridge', 'tower', 'road', 'architecture', 'garden']) > 0) {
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
    var ocr = TextRecognizer();
    setState(() => status = 'Chehre seekh raha hai...');
    await enroll(faces);
    final faceOn = fid != null;
    final cf = await cacheFile;
    final cache = <String, String>{};
    try {
      if (await cf.exists()) {
        (jsonDecode(await cf.readAsString()) as Map).forEach((k, v) => cache[k as String] = v as String);
      }
    } catch (_) {}
    var done = 0, total = 0, fresh = 0;
    final clock = Stopwatch()..start();
    try {
      final files = await findPhotos();
      total = files.length;
      for (var i = 0; i < files.length; i++) {
        if (stop) break;
        if (i % 3 == 0) {
          final eta = fresh > 5 ? ' ~${(clock.elapsedMilliseconds / fresh * (total - i) / 60000).ceil()} min baki' : '';
          setState(() => status = 'Check ho rahi hai ${i + 1} / $total$eta  (Stop se rok sakte ho)');
        }
        final path = files[i].path;
        try {
          var c = cache[path]?.split('|').first;
          if (c == null) {
            try {
              c = await classify(files[i], i, labeler, faces, ocr).timeout(const Duration(seconds: 15));
            } on TimeoutException {
              c = 'Others';
              lastBlur = -1;
              lastHash = '';
              final ol = labeler, of = faces;
              labeler = newLabeler();
              faces = FaceDetector(options: FaceDetectorOptions());
              ol.close().catchError((_) {});
              of.close().catchError((_) {});
              final oo = ocr;
              ocr = TextRecognizer();
              oo.close().catchError((_) {});
            }
            cache[path] = '$c|$lastBlur|$lastHash';
            fresh++;
            if (fresh % 40 == 0) await cf.writeAsString(jsonEncode(cache));
            if (fresh % 250 == 0) {
              await labeler.close();
              await faces.close();
              await ocr.close();
              labeler = newLabeler();
              faces = FaceDetector(options: FaceDetectorOptions());
              ocr = TextRecognizer();
            }
          }
          plan.putIfAbsent(c, () => []).add(path);
        } catch (_) {}
        done = i + 1;
      }
      markDuplicates(cache);
    } finally {
      try {
        await cf.writeAsString(jsonEncode(cache));
      } catch (_) {}
      try {
        await svc.invokeMethod('stop');
      } catch (_) {}
      await labeler.close();
      await faces.close();
      await ocr.close();
      fid?.itp.close();
      fid = null;
      setState(() {
        busy = false;
        scanning = false;
        status = total == 0
            ? 'Koi photo nahi mili.'
            : '$done / $total photos check hui. Folder kholke dekho, galat photo par tap karke hatao, phir Move dabao.${faceOn ? '' : ' (Me/Wife face match band raha: model load nahi hua)'}';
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
      if (offCats.contains(c)) continue;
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
      plan.removeWhere((k, v) => !offCats.contains(k));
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

  int get activeCount => plan.entries
      .where((e) => !offCats.contains(e.key))
      .fold(0, (a, e) => a + e.value.where((p) => !skip.contains(p)).length);

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final dark = cs.brightness == Brightness.dark;
    final tile = dark ? Color.alphaBlend(cs.primary.withOpacity(0.08), cs.surface) : Colors.white;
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
                  tooltip: 'Settings',
                  onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                          builder: (_) => SettingsPage(
                              dateWise: dateWise,
                              thr: thr,
                              onDate: (v) {
                                setState(() => dateWise = v);
                                saveSettings();
                              },
                              onThr: (v) {
                                setState(() => thr = v);
                                saveSettings();
                              },
                              onSave: saveSettings))),
                  icon: const Icon(Icons.settings_outlined)),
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
                          onSelected: busy ? null : (_) { setState(() => limit = v); saveSettings(); }),
                  ]))),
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
                                                MaterialPageRoute(builder: (_) => Preview(c, plan[c]!, skip, reassign)));
                                            setState(() {});
                                          },
                                    child: Padding(
                                        padding: const EdgeInsets.all(16),
                                        child: Column(
                                            crossAxisAlignment: CrossAxisAlignment.start,
                                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                            children: [
                                              Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
                                                Icon(catIcons[c], color: cs.primary),
                                                IconButton(
                                                    visualDensity: VisualDensity.compact,
                                                    padding: EdgeInsets.zero,
                                                    constraints: const BoxConstraints(),
                                                    onPressed: busy
                                                        ? null
                                                        : () => setState(() =>
                                                            offCats.contains(c) ? offCats.remove(c) : offCats.add(c)),
                                                    icon: Icon(
                                                        offCats.contains(c)
                                                            ? Icons.radio_button_unchecked
                                                            : Icons.check_circle,
                                                        color: cs.primary,
                                                        size: 22)),
                                              ]),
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
  const Preview(this.title, this.paths, this.skip, this.onMove, {super.key});
  final Future<void> Function(String, String, String) onMove;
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
                onLongPress: () => showModalBottomSheet(
                    context: context,
                    builder: (sheet) => SafeArea(
                        child: ListView(shrinkWrap: true, children: [
                      ListTile(
                          leading: const Icon(Icons.zoom_in),
                          title: const Text('Bada dekho'),
                          onTap: () {
                            Navigator.pop(sheet);
                            showDialog(
                                context: context,
                                builder: (_) => Dialog(
                                    child: InteractiveViewer(child: Image.file(File(p), cacheWidth: 1600))));
                          }),
                      const Padding(
                          padding: EdgeInsets.fromLTRB(16, 8, 16, 4), child: Text('Doosre folder mein daalo')),
                      Padding(
                          padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
                          child: Wrap(spacing: 8, children: [
                            for (final c in cats)
                              if (c != widget.title)
                                ActionChip(
                                    label: Text(c),
                                    onPressed: () async {
                                      Navigator.pop(sheet);
                                      await widget.onMove(p, widget.title, c);
                                      setState(() {});
                                    }),
                          ])),
                    ]))),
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

class SettingsPage extends StatefulWidget {
  const SettingsPage(
      {super.key,
      required this.dateWise,
      required this.thr,
      required this.onDate,
      required this.onThr,
      required this.onSave});
  final bool dateWise;
  final double thr;
  final void Function(bool) onDate;
  final void Function(double) onThr;
  final VoidCallback onSave;
  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late bool dw = widget.dateWise;
  late double t = widget.thr;
  static const side = EdgeInsets.symmetric(horizontal: 20);

  Widget section(String label) => Padding(
      padding: const EdgeInsets.fromLTRB(20, 24, 20, 8),
      child: Text(label,
          style: Theme.of(context)
              .textTheme
              .titleSmall
              ?.copyWith(color: Theme.of(context).colorScheme.primary, fontWeight: FontWeight.w700)));

  Future<void> copyInsta() async {
    await Clipboard.setData(const ClipboardData(text: '@mohsinmk56'));
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('@mohsinmk56 copy ho gaya')));
    }
  }

  Future<void> openInsta() async {
    try {
      await linkCh.invokeMethod('open', 'https://instagram.com/mohsinmk56');
    } catch (_) {
      await copyInsta();
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final tt = Theme.of(context).textTheme;
    final dark = cs.brightness == Brightness.dark;
    final card = dark ? Color.alphaBlend(cs.primary.withOpacity(0.08), cs.surface) : Colors.white;
    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(padding: const EdgeInsets.only(bottom: 32), children: [
        section('THEME'),
        Padding(
            padding: side,
            child: Wrap(spacing: 8, children: [
              for (final (m, label) in [(ThemeMode.dark, 'Dark'), (ThemeMode.light, 'Light'), (ThemeMode.system, 'Auto')])
                ChoiceChip(
                    label: Text(label),
                    selected: themeMode.value == m,
                    onSelected: (_) {
                      themeMode.value = m;
                      widget.onSave();
                      setState(() {});
                    }),
            ])),
        Padding(
            padding: const EdgeInsets.fromLTRB(20, 16, 20, 0),
            child: Wrap(spacing: 16, runSpacing: 12, children: [
              for (var i = 0; i < palettes.length; i++)
                GestureDetector(
                    onTap: () {
                      themeIdx.value = i;
                      widget.onSave();
                      setState(() {});
                    },
                    child: Column(children: [
                      CircleAvatar(
                          radius: 24,
                          backgroundColor: palettes[i].$3,
                          child: themeIdx.value == i ? const Icon(Icons.check, color: Colors.black) : null),
                      const SizedBox(height: 4),
                      Text(palettes[i].$1, style: tt.bodySmall),
                    ])),
            ])),
        section('SORTING'),
        SwitchListTile(
            contentPadding: side,
            title: const Text('Mahine ke hisaab se sub-folder'),
            subtitle: const Text('Jaise Food/2026-12'),
            value: dw,
            onChanged: (v) {
              setState(() => dw = v);
              widget.onDate(v);
            }),
        Padding(
            padding: const EdgeInsets.fromLTRB(20, 12, 20, 0),
            child: Text('Face match sakhti (Me / Wife / Couple)', style: tt.bodyLarge)),
        Padding(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 0),
            child: Wrap(spacing: 8, children: [
              for (final (v, label) in [(0.7, 'Strict'), (0.6, 'Normal'), (0.5, 'Loose')])
                ChoiceChip(
                    label: Text(label),
                    selected: t == v,
                    onSelected: (_) {
                      setState(() => t = v);
                      widget.onThr(v);
                    }),
            ])),
        Padding(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 0),
            child: Text('Badalne ke baad upar 🧹 dabake dobara Scan karo.', style: tt.bodySmall)),
        section('DEVELOPER'),
        Container(
            margin: side,
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(color: card, borderRadius: BorderRadius.circular(20)),
            child: Column(children: [
              Row(children: [
                CircleAvatar(
                    radius: 28,
                    backgroundColor: cs.primary,
                    child: Text('M', style: tt.titleLarge?.copyWith(color: cs.surface, fontWeight: FontWeight.w700))),
                const SizedBox(width: 16),
                Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text('Mohsin MK', style: tt.titleLarge?.copyWith(fontWeight: FontWeight.w700)),
                  Text('Developer', style: tt.bodyMedium),
                ])),
              ]),
              const SizedBox(height: 12),
              ListTile(
                  contentPadding: EdgeInsets.zero,
                  leading: Icon(Icons.camera_alt_outlined, color: cs.primary),
                  title: const Text('Instagram'),
                  subtitle: const Text('@mohsinmk56'),
                  onTap: openInsta,
                  trailing: Row(mainAxisSize: MainAxisSize.min, children: [
                    IconButton(tooltip: 'Copy', onPressed: copyInsta, icon: const Icon(Icons.copy)),
                    IconButton(tooltip: 'Kholo', onPressed: openInsta, icon: const Icon(Icons.open_in_new)),
                  ])),
            ])),
        Padding(
            padding: const EdgeInsets.only(top: 24),
            child: Center(
                child: Text('Photo Sorter v1.0\nMade by Mohsin MK', textAlign: TextAlign.center, style: tt.bodySmall))),
      ]),
    );
  }
}
