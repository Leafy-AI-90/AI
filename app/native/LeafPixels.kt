package sg.leafyai.field

import android.graphics.*
import android.net.Uri
import android.util.Base64
import androidx.exifinterface.media.ExifInterface
import com.facebook.react.ReactPackage
import com.facebook.react.bridge.*
import com.facebook.react.uimanager.ViewManager
import java.io.File
import java.util.concurrent.Executors

class LeafPixelsPackage : ReactPackage {
  override fun createNativeModules(context: ReactApplicationContext): List<NativeModule> = listOf(LeafPixels(context))
  override fun createViewManagers(context: ReactApplicationContext): List<ViewManager<*, *>> = emptyList()
}

// Keep a single compressed source open per pass. Decode only the requested
// region and return RGB bytes without a temporary PNG or a full-size bitmap.
@Suppress("DEPRECATION")
class LeafPixels(context: ReactApplicationContext) : ReactContextBaseJavaModule(context) {
  override fun getName() = "LeafPixels"
  private val worker = Executors.newSingleThreadExecutor()
  private val sources = mutableMapOf<Int, BitmapRegionDecoder>()
  private var next = 0
  private val transforms = mutableMapOf<Int, Matrix>()

  private fun run(p: Promise, action: () -> Any?) {
    worker.execute {
      try { p.resolve(action()) } catch (e: Exception) { p.reject("PIXELS", e) }
    }
  }

  @ReactMethod fun open(uri: String, p: Promise) = run(p) {
    val file = File(requireNotNull(Uri.parse(uri).path)).canonicalFile
    require(file.path.startsWith(reactApplicationContext.filesDir.canonicalPath + "/scans/"))
    val exif = ExifInterface(file.path)
    val decoder = requireNotNull(BitmapRegionDecoder.newInstance(file.path, false))
    val matrix = Matrix()
    if (exif.isFlipped) matrix.setScale(-1f, 1f)
    matrix.postRotate(exif.rotationDegrees.toFloat())
    val rect = RectF(0f, 0f, decoder.width.toFloat(), decoder.height.toFloat())
    matrix.mapRect(rect)
    matrix.postTranslate(-rect.left, -rect.top)
    val id = ++next
    sources[id] = decoder
    transforms[id] = matrix
    Arguments.createMap().apply {
      putInt("id", id)
      putInt("width", Math.round(rect.width()))
      putInt("height", Math.round(rect.height()))
    }
  }

  @ReactMethod fun read(id: Int,x: Int,y: Int,w: Int,h: Int,ow: Int,oh: Int,p: Promise) = run(p) {
    val decoder = requireNotNull(sources[id])
    val transform = requireNotNull(transforms[id])
    val inverse = Matrix()
    require(transform.invert(inverse))
    val box = RectF(x.toFloat(),y.toFloat(),(x+w).toFloat(),(y+h).toFloat())
    inverse.mapRect(box)
    val raw = Rect()
    box.round(raw)
    var sample = 1
    while (sample * 2 <= minOf(w/ow,h/oh)) sample *= 2
    val bitmap = requireNotNull(decoder.decodeRegion(raw,BitmapFactory.Options().apply { inSampleSize = sample }))
    try {
      val output = Bitmap.createBitmap(ow,oh,Bitmap.Config.ARGB_8888)
      try {
        val m = Matrix(transform)
        m.preTranslate(raw.left.toFloat(),raw.top.toFloat())
        m.preScale(raw.width().toFloat()/bitmap.width,raw.height().toFloat()/bitmap.height)
        m.postTranslate(-x.toFloat(),-y.toFloat())
        m.postScale(ow.toFloat()/w,oh.toFloat()/h)
        Canvas(output).drawBitmap(bitmap,m,Paint(Paint.FILTER_BITMAP_FLAG))
        val row = IntArray(ow)
        val bytes = ByteArray(ow*oh*3)
        var pos = 0
        for (j in 0 until oh) {
          output.getPixels(row,0,ow,0,j,ow,1)
          for (v in row) {
            bytes[pos++] = (v shr 16).toByte()
            bytes[pos++] = (v shr 8).toByte()
            bytes[pos++] = v.toByte()
          }
        }
        Base64.encodeToString(bytes,Base64.NO_WRAP)
      } finally { output.recycle() }
    } finally { bitmap.recycle() }
  }

  @ReactMethod fun close(id: Int,p: Promise) = run(p) {
    sources.remove(id)?.recycle()
    transforms.remove(id)
    null
  }
  override fun invalidate() {
    worker.execute { sources.values.forEach { it.recycle() }; sources.clear(); transforms.clear() }
    worker.shutdown()
    super.invalidate()
  }
}
