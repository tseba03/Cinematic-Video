package com.cinematic.motog34

import android.Manifest
import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.opengl.*
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.*
import android.widget.*
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenterResult
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetectorResult
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * CINEMATIC VIDEO - OPTIMIZAT PENTRU MOTOROLA MOTO G34 5G (Snapdragon 695 / Adreno 619)
 * - Senzor Principal 50MP (Camera ID "0") fără distorsiuni wide/macro
 * - Framing Cinematic 1.2x (echivalent obiectiv portret, fără efect fisheye)
 * - Detecție & Urmărire Automată Animale (Câini, Pisici) + Portrete + Tap-to-Track
 */
class MainActivity : ComponentActivity() {

    companion object {
        private const val TAG = "CinematicG34"
        private val VIDEO_SIZE = Size(1920, 1080)
        private const val VIDEO_FPS = 30
        private const val VIDEO_BITRATE = 16_000_000
        private const val SEGMENTER_MODEL = "selfie_segmenter.tflite"
        private const val OBJECT_DETECTOR_MODEL = "efficientdet_lite0.tflite"
        private const val CINEMATIC_FOCAL_CROP_ZOOM = 1.20f // Elimină distorsiunea wide, ca pe iPhone
    }

    private lateinit var textureView: TextureView
    private lateinit var btnRecord: ImageButton
    private lateinit var seekAperture: SeekBar
    private lateinit var txtAperture: TextView
    private lateinit var txtTimer: TextView
    private lateinit var txtSubjectBadge: TextView
    private lateinit var focusRing: View
    private lateinit var switchCinematicGrade: Switch

    private lateinit var cameraExecutor: ExecutorService
    private var glRenderer: CinematicGLRenderer? = null
    @Volatile private var imageSegmenter: ImageSegmenter? = null
    @Volatile private var objectDetector: ObjectDetector? = null

    private var cameraControl: CameraControl? = null
    private val isRecording = AtomicBoolean(false)
    private var recordingStartTime = 0L
    private val timerHandler = android.os.Handler(android.os.Looper.getMainLooper())

    @Volatile private var currentApertureFStop: Float = 2.0f
    @Volatile private var targetFocusPoint = floatArrayOf(0.5f, 0.5f)
    @Volatile private var targetSubjectRadius = floatArrayOf(0.24f, 0.32f)
    @Volatile private var enableCinematicColor = true
    @Volatile private var manualSubjectLock = false
    @Volatile private var lastAutoFocusTimestamp = 0L

    private val latestMaskBuffer = AtomicReference<ByteBuffer?>(null)
    @Volatile private var maskWidth = 256
    @Volatile private var maskHeight = 256
    @Volatile private var personDetectedRatio = 0f

    // Tracker vizual pentru urmărirea subiectului (câine / obiect atins)
    private var trackedPatch: IntArray? = null
    private val patchSize = 24
    @Volatile private var trackedNormX = 0.5f
    @Volatile private var trackedNormY = 0.5f
    @Volatile private var pendingTemplateCapture = false

    private val requiredPermissions = arrayOf(
        Manifest.permission.CAMERA,
        Manifest.permission.RECORD_AUDIO
    )

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        if (permissions[Manifest.permission.CAMERA] == true) {
            startCinematicPipeline()
        } else {
            Toast.makeText(this, "Permisiunea pentru cameră este obligatorie.", Toast.LENGTH_LONG).show()
            finish()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        cameraExecutor = Executors.newFixedThreadPool(3)

        buildCinematicUI()

        if (hasCameraPermission()) {
            startCinematicPipeline()
        } else {
            permissionLauncher.launch(requiredPermissions)
        }
    }

    private fun startCinematicPipeline() {
        cameraExecutor.execute {
            initMediaPipeModelsSafe()
        }
        setupTextureViewAndCamera()
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun buildCinematicUI() {
        val rootLayout = FrameLayout(this).apply {
            setBackgroundColor(android.graphics.Color.BLACK)
        }

        textureView = TextureView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }
        rootLayout.addView(textureView)

        focusRing = View(this).apply {
            layoutParams = FrameLayout.LayoutParams(180, 180)
            background = android.graphics.drawable.GradientDrawable().apply {
                setStroke(4, android.graphics.Color.parseColor("#FFD60A"))
                setColor(android.graphics.Color.TRANSPARENT)
                cornerRadius = 18f
            }
            visibility = View.GONE
        }
        rootLayout.addView(focusRing)

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(36, 64, 36, 24)
            setBackgroundColor(android.graphics.Color.parseColor("#66000000"))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP
            )
        }

        txtAperture = TextView(this).apply {
            text = "f/2.0"
            setTextColor(android.graphics.Color.parseColor("#FFD60A"))
            textSize = 16f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setPadding(24, 10, 24, 10)
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(android.graphics.Color.parseColor("#33FFD60A"))
                cornerRadius = 30f
            }
        }

        txtTimer = TextView(this).apply {
            text = "00:00:00"
            setTextColor(android.graphics.Color.WHITE)
            textSize = 16f
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }

        switchCinematicGrade = Switch(this).apply {
            text = "FILM LUT "
            setTextColor(android.graphics.Color.WHITE)
            isChecked = true
            setOnCheckedChangeListener { _, isChecked ->
                enableCinematicColor = isChecked
            }
        }

        topBar.addView(txtAperture)
        topBar.addView(txtTimer)
        topBar.addView(switchCinematicGrade)
        rootLayout.addView(topBar)

        txtSubjectBadge = TextView(this).apply {
            text = "SENZOR PRINCIPAL 50MP • AI ACTIV"
            setTextColor(android.graphics.Color.parseColor("#FFD60A"))
            textSize = 11f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setPadding(28, 10, 28, 10)
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(android.graphics.Color.parseColor("#99111111"))
                cornerRadius = 40f
                setStroke(2, android.graphics.Color.parseColor("#55FFD60A"))
            }
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.CENTER_HORIZONTAL
            ).apply {
                topMargin = 165
            }
        }
        rootLayout.addView(txtSubjectBadge)

        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setPadding(48, 24, 48, 64)
            setBackgroundColor(android.graphics.Color.parseColor("#88000000"))
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM
            )
        }

        val lblDepth = TextView(this).apply {
            text = "PROFUNZIME CÂMP (BOKEH OPTIC)"
            setTextColor(android.graphics.Color.LTGRAY)
            textSize = 11f
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, 12)
        }

        seekAperture = SeekBar(this).apply {
            max = 100
            progress = 20
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                setMargins(0, 0, 0, 36)
            }
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    val normalized = progress / 100f
                    currentApertureFStop = 1.4f + (normalized * normalized * 14.6f)
                    txtAperture.text = String.format(Locale.US, "f/%.1f", currentApertureFStop)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) {}
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }

        btnRecord = ImageButton(this).apply {
            layoutParams = LinearLayout.LayoutParams(180, 180)
            background = createRecordButtonDrawable(false)
            setOnClickListener { toggleRecording() }
        }

        bottomPanel.addView(lblDepth)
        bottomPanel.addView(seekAperture)
        bottomPanel.addView(btnRecord)
        rootLayout.addView(bottomPanel)

        textureView.setOnTouchListener { _, event ->
            if (event.action == MotionEvent.ACTION_DOWN && textureView.width > 0 && textureView.height > 0) {
                val x = event.x / textureView.width.toFloat()
                val y = event.y / textureView.height.toFloat()
                triggerRackFocus(event.x, event.y, x, y, isManual = true)
            }
            true
        }

        setContentView(rootLayout)
    }

    private fun createRecordButtonDrawable(recording: Boolean): android.graphics.drawable.Drawable {
        return android.graphics.drawable.GradientDrawable().apply {
            shape = if (recording) android.graphics.drawable.GradientDrawable.RECTANGLE
                    else android.graphics.drawable.GradientDrawable.OVAL
            if (recording) cornerRadius = 24f
            setColor(android.graphics.Color.parseColor("#FF3B30"))
            setStroke(10, android.graphics.Color.WHITE)
        }
    }

    private fun initMediaPipeModelsSafe() {
        try {
            assets.open(SEGMENTER_MODEL).close()
            val baseOptions = BaseOptions.builder()
                .setDelegate(Delegate.CPU)
                .setModelAssetPath(SEGMENTER_MODEL)
                .build()

            val options = ImageSegmenter.ImageSegmenterOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setOutputConfidenceMasks(true)
                .setOutputCategoryMask(false)
                .setResultListener { result: ImageSegmenterResult, _ ->
                    processSegmentationResult(result)
                }
                .setErrorListener { error ->
                    Log.e(TAG, "Eroare Segmenter: ${error.message}")
                }
                .build()

            imageSegmenter = ImageSegmenter.createFromOptions(this, options)
        } catch (t: Throwable) {
            Log.e(TAG, "Eroare inițializare Segmenter: ${t.message}", t)
        }

        try {
            assets.open(OBJECT_DETECTOR_MODEL).close()
            val detectorBase = BaseOptions.builder()
                .setDelegate(Delegate.CPU)
                .setModelAssetPath(OBJECT_DETECTOR_MODEL)
                .build()

            val detectorOptions = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(detectorBase)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setMaxResults(4)
                .setScoreThreshold(0.38f)
                .setCategoryAllowlist(listOf("dog", "cat", "bird", "horse", "sheep", "cow", "person"))
                .setResultListener { result: ObjectDetectorResult, image ->
                    processAnimalAndSubjectDetection(result, image.width, image.height)
                }
                .setErrorListener { error ->
                    Log.e(TAG, "Eroare ObjectDetector: ${error.message}")
                }
                .build()

            objectDetector = ObjectDetector.createFromOptions(this, detectorOptions)
        } catch (t: Throwable) {
            Log.e(TAG, "Eroare inițializare ObjectDetector: ${t.message}", t)
        }
    }

    private fun processAnimalAndSubjectDetection(result: ObjectDetectorResult, imgW: Int, imgH: Int) {
        val detections = result.detections()
        if (detections.isEmpty() || imgW <= 0 || imgH <= 0) return

        val preferredAnimal = detections.firstOrNull { det ->
            val cat = det.categories().firstOrNull()?.categoryName()?.lowercase(Locale.US) ?: ""
            cat == "dog" || cat == "cat" || cat == "bird" || cat == "horse"
        } ?: detections.firstOrNull() ?: return

        val categoryName = preferredAnimal.categories().firstOrNull()?.categoryName()?.lowercase(Locale.US) ?: "subiect"
        val box = preferredAnimal.boundingBox()

        val centerX = (box.centerX() / imgW.toFloat()).coerceIn(0.05f, 0.95f)
        val centerY = (box.centerY() / imgH.toFloat()).coerceIn(0.05f, 0.95f)
        val radiusX = ((box.width() / imgW.toFloat()) * 0.58f).coerceIn(0.14f, 0.48f)
        val radiusY = ((box.height() / imgH.toFloat()) * 0.58f).coerceIn(0.16f, 0.55f)

        val distToManual = kotlin.math.hypot(centerX - trackedNormX, centerY - trackedNormY)
        if (!manualSubjectLock || distToManual < 0.25f) {
            trackedNormX = trackedNormX * 0.35f + centerX * 0.65f
            trackedNormY = trackedNormY * 0.35f + centerY * 0.65f
            targetFocusPoint = floatArrayOf(trackedNormX, 1.0f - trackedNormY)
            targetSubjectRadius = floatArrayOf(radiusX, radiusY)
            pendingTemplateCapture = true

            val labelRo = when (categoryName) {
                "dog" -> "CÂINE DETECTAT • URMĂRIRE ACTIVĂ"
                "cat" -> "PISICĂ DETECTATĂ • URMĂRIRE ACTIVĂ"
                "bird" -> "PASĂRE DETECTATĂ • URMĂRIRE"
                "person" -> "PERSOANĂ • MOD PORTRET"
                else -> "SUBIECT • URMĂRIRE ACTIVĂ"
            }

            runOnUiThread {
                txtSubjectBadge.text = labelRo
                if (textureView.width > 0 && textureView.height > 0) {
                    val boxW = (box.width() / imgW.toFloat() * textureView.width).toInt().coerceIn(130, 520)
                    val boxH = (box.height() / imgH.toFloat() * textureView.height).toInt().coerceIn(130, 620)
                    val params = focusRing.layoutParams
                    params.width = boxW
                    params.height = boxH
                    focusRing.layoutParams = params
                    focusRing.x = trackedNormX * textureView.width - boxW / 2f
                    focusRing.y = trackedNormY * textureView.height - boxH / 2f
                    focusRing.visibility = View.VISIBLE
                }
            }

            val now = System.currentTimeMillis()
            if (now - lastAutoFocusTimestamp > 1200 && textureView.width > 0 && textureView.height > 0) {
                lastAutoFocusTimestamp = now
                triggerHardwareAutofocusOnly(trackedNormX * textureView.width, trackedNormY * textureView.height)
            }
        }
    }

    private fun processSegmentationResult(result: ImageSegmenterResult) {
        try {
            val masksOptional = result.confidenceMasks()
            if (masksOptional.isPresent && masksOptional.get().isNotEmpty()) {
                val maskImage = masksOptional.get()[0]
                val w = maskImage.width
                val h = maskImage.height
                maskWidth = w
                maskHeight = h

                val floatBuffer = ByteBufferExtractor.extract(maskImage).asFloatBuffer()
                val byteBuffer = ByteBuffer.allocateDirect(w * h)
                floatBuffer.rewind()
                var foregroundPixels = 0
                for (i in 0 until (w * h)) {
                    val confidence = floatBuffer.get().coerceIn(0f, 1f)
                    if (confidence > 0.5f) foregroundPixels++
                    byteBuffer.put((confidence * 255f).toInt().toByte())
                }
                personDetectedRatio = foregroundPixels.toFloat() / (w * h).toFloat()
                byteBuffer.rewind()
                latestMaskBuffer.set(byteBuffer)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Eroare procesare mască: ${e.message}")
        }
    }

    private fun setupTextureViewAndCamera() {
        val startRenderer: (SurfaceTexture, Int, Int) -> Unit = { st, w, h ->
            if (glRenderer == null) {
                glRenderer = CinematicGLRenderer(Surface(st), w, h) { cameraSurfaceTexture ->
                    runOnUiThread { startCameraX(cameraSurfaceTexture) }
                }
                glRenderer?.start()
            }
        }

        if (textureView.isAvailable && textureView.surfaceTexture != null) {
            startRenderer(textureView.surfaceTexture!!, textureView.width, textureView.height)
        }

        textureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                startRenderer(surface, width, height)
            }

            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
                glRenderer?.updateViewport(width, height)
            }

            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                glRenderer?.release()
                glRenderer = null
                return true
            }

            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}
        }
    }

    /**
     * Selectează strict senzorul principal de 50MP (Camera ID "0" / distanța focală cea mai mare de pe spate)
     * evitând complet senzorul secundar wide/macro de pe Motorola Moto G34 5G.
     */
    @OptIn(ExperimentalCamera2Interop::class)
    private fun selectMain50MPCamera(cameraProvider: ProcessCameraProvider): CameraSelector {
        val backCameras = cameraProvider.availableCameraInfos.filter { info ->
            val lensFacing = Camera2CameraInfo.from(info)
                .getCameraCharacteristic(CameraCharacteristics.LENS_FACING)
            lensFacing == CameraCharacteristics.LENS_FACING_BACK
        }

        val mainSensor = backCameras.firstOrNull { info ->
            Camera2CameraInfo.from(info).cameraId == "0"
        } ?: backCameras.maxByOrNull { info ->
            val focalLengths = Camera2CameraInfo.from(info)
                .getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            focalLengths?.maxOrNull() ?: 0f
        }

        return if (mainSensor != null) {
            CameraSelector.Builder()
                .addCameraFilter { cameraInfos ->
                    cameraInfos.filter { it == mainSensor }
                }
                .build()
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }
    }

    @SuppressLint("RestrictedApi")
    private fun startCameraX(glSurfaceTexture: SurfaceTexture) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            try {
                val cameraProvider = cameraProviderFuture.get()

                val resolutionSelector = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                    .setResolutionStrategy(
                        ResolutionStrategy(VIDEO_SIZE, ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                    )
                    .build()

                val preview = Preview.Builder()
                    .setResolutionSelector(resolutionSelector)
                    .build()

                preview.setSurfaceProvider { request ->
                    glSurfaceTexture.setDefaultBufferSize(
                        request.resolution.width,
                        request.resolution.height
                    )
                    glRenderer?.setCameraBufferSize(request.resolution.width, request.resolution.height)
                    val surface = Surface(glSurfaceTexture)
                    request.provideSurface(surface, cameraExecutor) {
                        surface.release()
                    }
                }

                val analysisResolution = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                    .setResolutionStrategy(
                        ResolutionStrategy(Size(640, 360), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                    )
                    .build()

                val imageAnalysis = ImageAnalysis.Builder()
                    .setResolutionSelector(analysisResolution)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                    analyzeFrameForBokeh(imageProxy)
                }

                val mainCameraSelector = selectMain50MPCamera(cameraProvider)

                cameraProvider.unbindAll()
                val camera = cameraProvider.bindToLifecycle(
                    this,
                    mainCameraSelector,
                    preview,
                    imageAnalysis
                )
                cameraControl = camera.cameraControl

                // Aplicăm un zoom optic/crop subtil 1.2x (exact ca obiectivul Cinematic de pe iPhone)
                // pentru a elimina complet efectul de unghi larg / distorsiune de margine
                cameraControl?.setZoomRatio(CINEMATIC_FOCAL_CROP_ZOOM)
            } catch (e: Exception) {
                Log.e(TAG, "Eroare CameraX: ${e.message}", e)
                Toast.makeText(this, "Eroare cameră: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrameForBokeh(imageProxy: ImageProxy) {
        val segmenter = imageSegmenter
        val detector = objectDetector
        try {
            val bitmap = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees.toFloat()
            val finalBitmap = if (rotation != 0f) {
                val matrix = Matrix().apply { postRotate(rotation) }
                Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            } else {
                bitmap
            }

            updateSubjectTracking(finalBitmap)

            val timestampMs = System.nanoTime() / 1_000_000
            val mpImage = BitmapImageBuilder(finalBitmap).build()

            detector?.detectAsync(mpImage, timestampMs)
            segmenter?.segmentAsync(mpImage, timestampMs)
        } catch (e: Exception) {
            Log.w(TAG, "Frame skip: ${e.message}")
        } finally {
            imageProxy.close()
        }
    }

    private fun updateSubjectTracking(frame: Bitmap) {
        val fw = frame.width
        val fh = frame.height
        if (fw <= patchSize * 2 || fh <= patchSize * 2) return

        val cx = (trackedNormX * fw).toInt().coerceIn(patchSize, fw - patchSize - 1)
        val cy = (trackedNormY * fh).toInt().coerceIn(patchSize, fh - patchSize - 1)

        if (pendingTemplateCapture) {
            val patch = IntArray(patchSize * patchSize)
            frame.getPixels(patch, 0, patchSize, cx - patchSize / 2, cy - patchSize / 2, patchSize, patchSize)
            trackedPatch = patch
            pendingTemplateCapture = false
            return
        }

        val template = trackedPatch ?: return
        if (!manualSubjectLock && focusRing.visibility != View.VISIBLE) return

        val searchRadius = 46
        val step = 4
        var bestScore = Long.MAX_VALUE
        var bestX = cx
        var bestY = cy

        val minX = (cx - searchRadius).coerceAtLeast(patchSize)
        val maxX = (cx + searchRadius).coerceAtMost(fw - patchSize - 1)
        val minY = (cy - searchRadius).coerceAtLeast(patchSize)
        val maxY = (cy + searchRadius).coerceAtMost(fh - patchSize - 1)

        val candidate = IntArray(patchSize * patchSize)
        var sy = minY
        while (sy <= maxY) {
            var sx = minX
            while (sx <= maxX) {
                frame.getPixels(candidate, 0, patchSize, sx - patchSize / 2, sy - patchSize / 2, patchSize, patchSize)
                var sad = 0L
                var i = 0
                while (i < candidate.size) {
                    val c1 = template[i]
                    val c2 = candidate[i]
                    val dr = ((c1 shr 16) and 0xFF) - ((c2 shr 16) and 0xFF)
                    val dg = ((c1 shr 8) and 0xFF) - ((c2 shr 8) and 0xFF)
                    val db = (c1 and 0xFF) - (c2 and 0xFF)
                    sad += kotlin.math.abs(dr) + kotlin.math.abs(dg) + kotlin.math.abs(db)
                    i += 2
                }
                if (sad < bestScore) {
                    bestScore = sad
                    bestX = sx
                    bestY = sy
                }
                sx += step
            }
            sy += step
        }

        trackedNormX = trackedNormX * 0.45f + (bestX.toFloat() / fw) * 0.55f
        trackedNormY = trackedNormY * 0.45f + (bestY.toFloat() / fh) * 0.55f
        targetFocusPoint = floatArrayOf(trackedNormX, 1.0f - trackedNormY)

        frame.getPixels(template, 0, patchSize, bestX - patchSize / 2, bestY - patchSize / 2, patchSize, patchSize)

        runOnUiThread {
            if (textureView.width > 0 && textureView.height > 0 && focusRing.visibility == View.VISIBLE) {
                focusRing.x = trackedNormX * textureView.width - focusRing.width / 2f
                focusRing.y = trackedNormY * textureView.height - focusRing.height / 2f
            }
        }
    }

    private fun triggerRackFocus(rawX: Float, rawY: Float, normX: Float, normY: Float, isManual: Boolean) {
        trackedNormX = normX
        trackedNormY = normY
        targetFocusPoint = floatArrayOf(normX, 1.0f - normY)
        targetSubjectRadius = floatArrayOf(0.22f, 0.28f)
        manualSubjectLock = isManual
        pendingTemplateCapture = true

        if (isManual) {
            txtSubjectBadge.text = "SUBIECT BLOCAT • URMĂRIRE ACTIVĂ"
        }

        val params = focusRing.layoutParams
        params.width = 180
        params.height = 180
        focusRing.layoutParams = params

        focusRing.x = rawX - 90f
        focusRing.y = rawY - 90f
        focusRing.visibility = View.VISIBLE
        focusRing.scaleX = 1.35f
        focusRing.scaleY = 1.35f
        focusRing.alpha = 1.0f

        focusRing.animate()
            .scaleX(1.0f)
            .scaleY(1.0f)
            .setDuration(220)
            .start()

        triggerHardwareAutofocusOnly(rawX, rawY)
    }

    private fun triggerHardwareAutofocusOnly(rawX: Float, rawY: Float) {
        try {
            val factory = SurfaceOrientedMeteringPointFactory(
                textureView.width.toFloat(),
                textureView.height.toFloat()
            )
            val point = factory.createPoint(rawX, rawY)
            val action = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                .setAutoCancelDuration(4, java.util.concurrent.TimeUnit.SECONDS)
                .build()
            cameraControl?.startFocusAndMetering(action)
        } catch (e: Exception) {
            Log.w(TAG, "Focus error: ${e.message}")
        }
    }

    private fun toggleRecording() {
        if (isRecording.get()) {
            stopRecording()
        } else {
            startRecording()
        }
    }

    private fun startRecording() {
        val renderer = glRenderer ?: return
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val fileName = "CINEMATIC_G34_$timestamp.mp4"
        val tempFile = File(cacheDir, fileName)

        renderer.startVideoEncoding(tempFile) { savedFile ->
            saveVideoToGallery(savedFile, fileName)
        }

        isRecording.set(true)
        recordingStartTime = System.currentTimeMillis()
        btnRecord.background = createRecordButtonDrawable(true)
        updateTimerLoop()
    }

    private fun stopRecording() {
        isRecording.set(false)
        glRenderer?.stopVideoEncoding()
        btnRecord.background = createRecordButtonDrawable(false)
        timerHandler.removeCallbacksAndMessages(null)
        txtTimer.text = "00:00:00"
    }

    private fun updateTimerLoop() {
        if (!isRecording.get()) return
        val elapsed = (System.currentTimeMillis() - recordingStartTime) / 1000
        val hrs = elapsed / 3600
        val mins = (elapsed % 3600) / 60
        val secs = elapsed % 60
        txtTimer.text = String.format(Locale.US, "%02d:%02d:%02d", hrs, mins, secs)
        timerHandler.postDelayed({ updateTimerLoop() }, 500)
    }

    private fun saveVideoToGallery(sourceFile: File, displayName: String) {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_DCIM}/CinematicCamera")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }

        val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
        if (uri != null) {
            contentResolver.openOutputStream(uri)?.use { outStream ->
                sourceFile.inputStream().use { inStream ->
                    inStream.copyTo(outStream)
                }
            }
            values.clear()
            values.put(MediaStore.Video.Media.IS_PENDING, 0)
            contentResolver.update(uri, values, null, null)
            sourceFile.delete()

            runOnUiThread {
                Toast.makeText(this, "Video Cinematic salvat în Galerie!", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onDestroy() {
        super.onDestroy()
        if (isRecording.get()) stopRecording()
        glRenderer?.release()
        try { imageSegmenter?.close() } catch (_: Exception) {}
        try { objectDetector?.close() } catch (_: Exception) {}
        cameraExecutor.shutdown()
    }

    private inner class CinematicGLRenderer(
        private val displaySurface: Surface,
        initWidth: Int,
        initHeight: Int,
        private val onCameraTextureReady: (SurfaceTexture) -> Unit
    ) : Thread("CinematicGLThread") {

        @Volatile private var running = true
        private var viewportWidth = initWidth
        private var viewportHeight = initHeight
        @Volatile private var camWidth = 1920
        @Volatile private var camHeight = 1080

        private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
        private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
        private var eglWindowSurface: EGLSurface = EGL14.EGL_NO_SURFACE
        private var eglEncoderSurface: EGLSurface = EGL14.EGL_NO_SURFACE

        private var cameraTextureId = 0
        private var maskTextureId = 0
        private lateinit var cameraSurfaceTexture: SurfaceTexture
        private val frameAvailable = AtomicBoolean(false)
        private var shaderProgram = 0

        private var mediaCodec: MediaCodec? = null
        private var mediaMuxer: MediaMuxer? = null
        private var videoTrackIndex = -1
        private var muxerStarted = false
        private var encodingOutputFile: File? = null
        private var onEncodingComplete: ((File) -> Unit)? = null
        private val isEncoding = AtomicBoolean(false)

        private var smoothFocusX = 0.5f
        private var smoothFocusY = 0.5f
        private var smoothRadiusX = 0.24f
        private var smoothRadiusY = 0.30f

        private val quadVertices: FloatBuffer = ByteBuffer.allocateDirect(16 * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .put(floatArrayOf(
                -1.0f, -1.0f, 0.0f, 0.0f,
                 1.0f, -1.0f, 1.0f, 0.0f,
                -1.0f,  1.0f, 0.0f, 1.0f,
                 1.0f,  1.0f, 1.0f, 1.0f
            )).apply { position(0) }

        fun updateViewport(w: Int, h: Int) {
            viewportWidth = w
            viewportHeight = h
        }

        fun setCameraBufferSize(w: Int, h: Int) {
            camWidth = w
            camHeight = h
        }

        override fun run() {
            try {
                initEGL()
                initGLResources()
                onCameraTextureReady(cameraSurfaceTexture)

                val transformMatrix = FloatArray(16)

                while (running) {
                    if (frameAvailable.compareAndSet(true, false)) {
                        cameraSurfaceTexture.updateTexImage()
                        cameraSurfaceTexture.getTransformMatrix(transformMatrix)
                        uploadLatestMaskToGPU()

                        smoothFocusX += (targetFocusPoint[0] - smoothFocusX) * 0.14f
                        smoothFocusY += (targetFocusPoint[1] - smoothFocusY) * 0.14f
                        smoothRadiusX += (targetSubjectRadius[0] - smoothRadiusX) * 0.12f
                        smoothRadiusY += (targetSubjectRadius[1] - smoothRadiusY) * 0.12f

                        EGL14.eglMakeCurrent(eglDisplay, eglWindowSurface, eglWindowSurface, eglContext)
                        GLES20.glViewport(0, 0, viewportWidth, viewportHeight)
                        drawCinematicFrame(transformMatrix, viewportWidth, viewportHeight)
                        EGL14.eglSwapBuffers(eglDisplay, eglWindowSurface)

                        if (isEncoding.get() && eglEncoderSurface != EGL14.EGL_NO_SURFACE) {
                            drainEncoder(false)
                            EGL14.eglMakeCurrent(eglDisplay, eglEncoderSurface, eglEncoderSurface, eglContext)
                            GLES20.glViewport(0, 0, VIDEO_SIZE.height, VIDEO_SIZE.width)
                            drawCinematicFrame(transformMatrix, VIDEO_SIZE.height, VIDEO_SIZE.width)
                            EGLExt.eglPresentationTimeANDROID(
                                eglDisplay,
                                eglEncoderSurface,
                                cameraSurfaceTexture.timestamp
                            )
                            EGL14.eglSwapBuffers(eglDisplay, eglEncoderSurface)
                        }
                    } else {
                        sleep(4)
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Eroare OpenGL: ${e.message}", e)
            } finally {
                releaseResources()
            }
        }

        private fun initEGL() {
            eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            val version = IntArray(2)
            EGL14.eglInitialize(eglDisplay, version, 0, version, 1)

            val attribList = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                0x3142, 1,
                EGL14.EGL_NONE
            )

            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            EGL14.eglChooseConfig(eglDisplay, attribList, 0, configs, 0, 1, numConfigs, 0)

            val contextAttribs = intArrayOf(
                EGL14.EGL_CONTEXT_CLIENT_VERSION, 2,
                EGL14.EGL_NONE
            )
            eglContext = EGL14.eglCreateContext(
                eglDisplay, configs[0], EGL14.EGL_NO_CONTEXT, contextAttribs, 0
            )

            val surfaceAttribs = intArrayOf(EGL14.EGL_NONE)
            eglWindowSurface = EGL14.eglCreateWindowSurface(
                eglDisplay, configs[0], displaySurface, surfaceAttribs, 0
            )
            EGL14.eglMakeCurrent(eglDisplay, eglWindowSurface, eglWindowSurface, eglContext)
        }

        private fun initGLResources() {
            val textures = IntArray(2)
            GLES20.glGenTextures(2, textures, 0)
            cameraTextureId = textures[0]
            maskTextureId = textures[1]

            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTextureId)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)

            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTextureId)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

            val emptyMask = ByteBuffer.allocateDirect(1).put(0.toByte()).apply { position(0) }
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, 1, 1, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, emptyMask
            )

            cameraSurfaceTexture = SurfaceTexture(cameraTextureId).apply {
                setOnFrameAvailableListener { frameAvailable.set(true) }
            }

            shaderProgram = createShaderProgram(VERTEX_SHADER, FRAGMENT_SHADER_CINEMATIC)
        }

        private fun uploadLatestMaskToGPU() {
            val buffer = latestMaskBuffer.getAndSet(null) ?: return
            val w = maskWidth
            val h = maskHeight
            if (buffer.remaining() < w * h) return

            GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTextureId)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D,
                0,
                GLES20.GL_LUMINANCE,
                w,
                h,
                0,
                GLES20.GL_LUMINANCE,
                GLES20.GL_UNSIGNED_BYTE,
                buffer
            )
        }

        private fun drawCinematicFrame(stMatrix: FloatArray, targetW: Int, targetH: Int) {
            GLES20.glUseProgram(shaderProgram)

            // Center-Crop proporțional (elimină orice întindere sau deformare pe verticală/orizontală)
            val portraitCamW = camHeight.toFloat().coerceAtLeast(1f)
            val portraitCamH = camWidth.toFloat().coerceAtLeast(1f)
            val camAspect = portraitCamW / portraitCamH
            val viewAspect = targetW.toFloat() / targetH.toFloat().coerceAtLeast(1f)

            var scaleX = 1.0f
            var scaleY = 1.0f
            if (viewAspect < camAspect) {
                scaleX = viewAspect / camAspect
            } else {
                scaleY = camAspect / viewAspect
            }

            quadVertices.position(0)
            val posLoc = GLES20.glGetAttribLocation(shaderProgram, "aPosition")
            GLES20.glEnableVertexAttribArray(posLoc)
            GLES20.glVertexAttribPointer(posLoc, 2, GLES20.GL_FLOAT, false, 16, quadVertices)

            quadVertices.position(2)
            val texLoc = GLES20.glGetAttribLocation(shaderProgram, "aTexCoord")
            GLES20.glEnableVertexAttribArray(texLoc)
            GLES20.glVertexAttribPointer(texLoc, 2, GLES20.GL_FLOAT, false, 16, quadVertices)

            GLES20.glUniform2f(
                GLES20.glGetUniformLocation(shaderProgram, "uCropScale"),
                scaleX, scaleY
            )
            GLES20.glUniformMatrix4fv(
                GLES20.glGetUniformLocation(shaderProgram, "uSTMatrix"),
                1, false, stMatrix, 0
            )
            GLES20.glUniform1f(
                GLES20.glGetUniformLocation(shaderProgram, "uAperture"),
                currentApertureFStop
            )
            GLES20.glUniform2f(
                GLES20.glGetUniformLocation(shaderProgram, "uFocusPoint"),
                smoothFocusX, smoothFocusY
            )
            GLES20.glUniform2f(
                GLES20.glGetUniformLocation(shaderProgram, "uSubjectRadius"),
                smoothRadiusX, smoothRadiusY
            )
            GLES20.glUniform1i(
                GLES20.glGetUniformLocation(shaderProgram, "uEnableGrade"),
                if (enableCinematicColor) 1 else 0
            )
            GLES20.glUniform1f(
                GLES20.glGetUniformLocation(shaderProgram, "uHasPerson"),
                if (personDetectedRatio > 0.04f) 1.0f else 0.0f
            )

            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTextureId)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(shaderProgram, "uCameraTex"), 0)

            GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTextureId)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(shaderProgram, "uMaskTex"), 1)

            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        }

        fun startVideoEncoding(outputFile: File, onComplete: (File) -> Unit) {
            try {
                encodingOutputFile = outputFile
                onEncodingComplete = onComplete

                val format = MediaFormat.createVideoFormat(
                    MediaFormat.MIMETYPE_VIDEO_AVC,
                    VIDEO_SIZE.height,
                    VIDEO_SIZE.width
                ).apply {
                    setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                    setInteger(MediaFormat.KEY_BIT_RATE, VIDEO_BITRATE)
                    setInteger(MediaFormat.KEY_FRAME_RATE, VIDEO_FPS)
                    setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
                }

                mediaCodec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC).apply {
                    configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                    val inputSurface = createInputSurface()

                    val configs = arrayOfNulls<EGLConfig>(1)
                    val numConfigs = IntArray(1)
                    val attribList = intArrayOf(
                        EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8,
                        EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                        0x3142, 1, EGL14.EGL_NONE
                    )
                    EGL14.eglChooseConfig(eglDisplay, attribList, 0, configs, 0, 1, numConfigs, 0)
                    eglEncoderSurface = EGL14.eglCreateWindowSurface(
                        eglDisplay, configs[0], inputSurface, intArrayOf(EGL14.EGL_NONE), 0
                    )
                    start()
                }

                mediaMuxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                videoTrackIndex = -1
                muxerStarted = false
                isEncoding.set(true)
            } catch (e: Exception) {
                Log.e(TAG, "Eroare pornire înregistrare: ${e.message}", e)
            }
        }

        fun stopVideoEncoding() {
            if (!isEncoding.compareAndSet(true, false)) return
            drainEncoder(true)
            try {
                mediaCodec?.stop()
                mediaCodec?.release()
                if (muxerStarted) {
                    mediaMuxer?.stop()
                }
                mediaMuxer?.release()
            } catch (e: Exception) {
                Log.e(TAG, "Eroare la oprirea encoderului", e)
            }
            if (eglEncoderSurface != EGL14.EGL_NO_SURFACE) {
                EGL14.eglDestroySurface(eglDisplay, eglEncoderSurface)
                eglEncoderSurface = EGL14.EGL_NO_SURFACE
            }
            encodingOutputFile?.let { file -> onEncodingComplete?.invoke(file) }
        }

        private fun drainEncoder(endOfStream: Boolean) {
            val codec = mediaCodec ?: return
            val muxer = mediaMuxer ?: return
            if (endOfStream) codec.signalEndOfInputStream()

            val bufferInfo = MediaCodec.BufferInfo()
            while (true) {
                val status = codec.dequeueOutputBuffer(bufferInfo, 0)
                if (status == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    if (!endOfStream) break
                } else if (status == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    videoTrackIndex = muxer.addTrack(codec.outputFormat)
                    muxer.start()
                    muxerStarted = true
                } else if (status >= 0) {
                    val encodedData = codec.getOutputBuffer(status) ?: continue
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                        bufferInfo.size = 0
                    }
                    if (bufferInfo.size != 0 && muxerStarted) {
                        encodedData.position(bufferInfo.offset)
                        encodedData.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(videoTrackIndex, encodedData, bufferInfo)
                    }
                    codec.releaseOutputBuffer(status, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                }
            }
        }

        fun release() {
            running = false
        }

        private fun releaseResources() {
            if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (eglWindowSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, eglWindowSurface)
                if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(eglDisplay, eglContext)
                EGL14.eglTerminate(eglDisplay)
            }
        }

        private fun createShaderProgram(vertexSrc: String, fragmentSrc: String): Int {
            val vs = compileShader(GLES20.GL_VERTEX_SHADER, vertexSrc)
            val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fragmentSrc)
            return GLES20.glCreateProgram().also {
                GLES20.glAttachShader(it, vs)
                GLES20.glAttachShader(it, fs)
                GLES20.glLinkProgram(it)
            }
        }

        private fun compileShader(type: Int, src: String): Int {
            return GLES20.glCreateShader(type).also {
                GLES20.glShaderSource(it, src)
                GLES20.glCompileShader(it)
            }
        }
    }
}

private const val VERTEX_SHADER = """
attribute vec4 aPosition;
attribute vec4 aTexCoord;
uniform mat4 uSTMatrix;
uniform vec2 uCropScale;
varying vec2 vTexCoord;
varying vec2 vScreenCoord;

void main() {
    gl_Position = aPosition;
    vec2 centeredUV = (aTexCoord.xy - 0.5) * uCropScale + 0.5;
    vScreenCoord = centeredUV;
    vTexCoord = (uSTMatrix * vec4(centeredUV, 0.0, 1.0)).xy;
}
"""

private const val FRAGMENT_SHADER_CINEMATIC = """
#extension GL_OES_EGL_image_external : require
precision highp float;

varying vec2 vTexCoord;
varying vec2 vScreenCoord;

uniform mat4 uSTMatrix;
uniform samplerExternalOES uCameraTex;
uniform sampler2D uMaskTex;
uniform float uAperture;
uniform vec2 uFocusPoint;
uniform vec2 uSubjectRadius;
uniform int uEnableGrade;
uniform float uHasPerson;

const float GOLDEN_ANGLE = 2.39996323;
const int BOKEH_SAMPLES = 28;

void main() {
    vec4 sharpColor = texture2D(uCameraTex, vTexCoord);

    vec2 maskUV = vec2(vScreenCoord.x, vScreenCoord.y);
    float maskCenter = texture2D(uMaskTex, maskUV).r;
    float maskBlur = (
        texture2D(uMaskTex, maskUV + vec2( 0.005,  0.005)).r +
        texture2D(uMaskTex, maskUV + vec2(-0.005,  0.005)).r +
        texture2D(uMaskTex, maskUV + vec2( 0.005, -0.005)).r +
        texture2D(uMaskTex, maskUV + vec2(-0.005, -0.005)).r
    ) * 0.25;
    float aiPersonMask = smoothstep(0.30, 0.75, mix(maskCenter, maskBlur, 0.5)) * uHasPerson;

    vec3 focusColor = texture2D(uCameraTex, (uSTMatrix * vec4(uFocusPoint, 0.0, 1.0)).xy).rgb;
    float colorSimilarity = 1.0 - smoothstep(0.08, 0.45, distance(sharpColor.rgb, focusColor));

    vec2 normalizedDelta = (vScreenCoord - uFocusPoint) / max(uSubjectRadius, vec2(0.12));
    float ellipticalDist = length(normalizedDelta);

    float subjectCore = 1.0 - smoothstep(0.65, 1.15, ellipticalDist);
    float subjectFurEdge = (1.0 - smoothstep(0.85, 1.55, ellipticalDist)) * colorSimilarity;
    float trackedSubjectMask = clamp(max(subjectCore, subjectFurEdge * 0.90), 0.0, 1.0);

    float finalSubjectSharpness = max(aiPersonMask, trackedSubjectMask);

    float progressiveDepth = clamp(
        (1.0 - finalSubjectSharpness) * smoothstep(0.55, 1.85, ellipticalDist + (1.0 - finalSubjectSharpness) * 0.45),
        0.0,
        1.0
    );

    float apertureFactor = clamp((5.6 - uAperture) / 4.2, 0.0, 1.0);
    float blurRadius = progressiveDepth * apertureFactor * 0.020;

    vec3 finalRGB = sharpColor.rgb;

    if (blurRadius > 0.0008) {
        vec3 accColor = vec3(0.0);
        float totalWeight = 0.0;

        for (int i = 0; i < BOKEH_SAMPLES; i++) {
            float fi = float(i);
            float r = sqrt((fi + 0.5) / float(BOKEH_SAMPLES)) * blurRadius;
            float theta = fi * GOLDEN_ANGLE;
            vec2 offset = vec2(cos(theta), sin(theta)) * r * vec2(1.0, 0.5625);

            vec3 sampleCol = texture2D(uCameraTex, vTexCoord + offset).rgb;

            float luma = dot(sampleCol, vec3(0.299, 0.587, 0.114));
            float bokehHighlight = 1.0 + pow(max(luma - 0.68, 0.0), 2.0) * 5.0;

            accColor += sampleCol * bokehHighlight;
            totalWeight += bokehHighlight;
        }
        vec3 bokehColor = accColor / totalWeight;
        finalRGB = mix(sharpColor.rgb, bokehColor, smoothstep(0.0, 0.25, progressiveDepth));
    }

    if (uEnableGrade == 1) {
        finalRGB = finalRGB * finalRGB * (3.0 - 2.0 * finalRGB);
        finalRGB.r = pow(finalRGB.r, 0.96);
        finalRGB.b = pow(finalRGB.b, 1.03);
    }

    gl_FragColor = vec4(finalRGB, 1.0);
}
"""
