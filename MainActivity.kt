package com.mksorter.photo_sorter

import android.media.MediaScannerConnection
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "scan")
            .setMethodCallHandler { call, result ->
                val paths = call.arguments<List<String>>() ?: emptyList()
                MediaScannerConnection.scanFile(this, paths.toTypedArray(), null, null)
                result.success(null)
            }
    }
}
