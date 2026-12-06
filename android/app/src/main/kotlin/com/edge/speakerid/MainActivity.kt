package com.edge.speakerid

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.WindowInsets
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.edge.speakerid.core.DecisionSmoother
import com.edge.speakerid.core.LivePipeline
import com.edge.speakerid.core.UNKNOWN_LABEL
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Single-screen UI built from framework widgets (no AndroidX dependency).
 *
 * Threads: UI on main; audio on the "mic" thread; model + database on one
 * worker thread, so Engine is never used concurrently.
 */
class MainActivity : Activity() {
    private val ui = Handler(Looper.getMainLooper())
    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private var engine: Engine? = null

    // live identification
    private var mic: MicRecorder? = null
    private val busy = AtomicBoolean(false)
    private val smoother = DecisionSmoother()
    private var pipeline: LivePipeline? = null

    // enrollment
    private val pendingClips = mutableListOf<FloatArray>()
    private var recordingClip = false

    private lateinit var status: TextView
    private lateinit var detail: TextView
    private lateinit var listenBtn: Button
    private lateinit var nameInput: EditText
    private lateinit var recordBtn: Button
    private lateinit var saveBtn: Button
    private lateinit var discardBtn: Button
    private lateinit var enrollInfo: TextView
    private lateinit var speakerList: LinearLayout
    private lateinit var diag: TextView
    private lateinit var selfTestBtn: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        setControlsEnabled(false)
        status.text = "Loading model…"
        worker.execute {
            try {
                val e = Engine(applicationContext)
                engine = e
                ui.post {
                    status.text = "Ready"
                    setControlsEnabled(true)
                    e.loadWarning?.let { toastDialog("Warning", it) }
                    refreshSpeakers()
                    refreshDiag()
                }
            } catch (t: Throwable) {
                Log.e(TAG, "init failed", t)
                ui.post { status.text = "Model failed to load"; detail.text = t.toString() }
            }
        }
    }

    override fun onPause() {
        super.onPause()
        stopListening()
    }

    override fun onDestroy() {
        mic?.stop()
        worker.execute { engine?.close() }
        worker.shutdown()
        super.onDestroy()
    }

    // ---------------------------------------------------------------- live mode
    private fun toggleListening() {
        if (mic?.isRunning == true) stopListening() else withMicPermission { startListening() }
    }

    private fun startListening() {
        val e = engine ?: return
        if (e.db.size == 0) {
            toastDialog("No speakers", "Enroll at least one speaker first.")
            return
        }
        val cal = e.calibration()
        val sr = e.embedder.sampleRate
        val pipe = LivePipeline((cal.windowSec * sr).toInt(), sr * HOP_MS / 1000, cal.minSpeechRatio)
        pipeline = pipe
        smoother.reset()
        // Snapshot the identifier: the DB cannot change while listening (enrollment stops listening).
        val identifier = worker.submit<com.edge.speakerid.core.Identifier> { e.identifier() }.get()
        status.text = "Listening…"
        detail.text = "Speak normally. Needs ~%.0f s of speech per decision.".format(cal.windowSec)
        listenBtn.text = "Stop listening"
        mic = MicRecorder(onChunk = { chunk ->
            for (ev in pipe.feed(chunk)) when (ev) {
                is LivePipeline.Event.Rejected -> ui.post { onSilence(ev.report.speechRatio) }
                is LivePipeline.Event.Window -> {
                    if (!busy.compareAndSet(false, true)) continue // previous window still running: drop
                    val samples = ev.samples
                    val ratio = ev.report.speechRatio
                    worker.execute {
                        try {
                            val t0 = System.nanoTime()
                            val r = identifier.identify(e.embedder.embed(samples))
                            val ms = (System.nanoTime() - t0) / 1_000_000
                            ui.post { onDecision(r, ms, ratio, cal.threshold) }
                        } catch (t: Throwable) {
                            Log.e(TAG, "inference failed", t)
                        } finally {
                            busy.set(false)
                        }
                    }
                }
            }
        }, onError = { msg -> ui.post { stopListening(); toastDialog("Microphone", msg) } })
        mic!!.start()
    }

    private fun stopListening() {
        mic?.stop()
        mic = null
        if (::listenBtn.isInitialized) listenBtn.text = "Start listening"
        if (engine != null && !recordingClip && ::status.isInitialized) status.text = "Ready"
    }

    private fun onDecision(r: com.edge.speakerid.core.IdResult, ms: Long, ratio: Float, thr: Float) {
        if (mic == null) return
        val shown = smoother.onDecision(r.display)
        status.text = shown ?: "…"
        status.setTextColor(if (shown == null || shown == UNKNOWN_LABEL) Color.DKGRAY else Color.rgb(0, 110, 60))
        val best = r.ranking.firstOrNull()
        detail.text = buildString {
            append("last window: ${r.display}")
            if (best != null) append("  score %.3f (threshold %.3f)".format(best.score, thr))
            append("\nspeech %d%% · inference %d ms".format((ratio * 100).toInt(), ms))
            if (r.ranking.size > 1) append("\n" + r.ranking.joinToString("  ") { "%s %.2f".format(it.label, it.score) })
        }
    }

    private fun onSilence(ratio: Float) {
        if (mic == null) return
        val shown = smoother.onSilence()
        if (shown == null) {
            status.text = "Listening…"
            status.setTextColor(Color.DKGRAY)
        }
        detail.text = "Waiting for speech (last window %d%% speech)".format((ratio * 100).toInt())
    }

    // --------------------------------------------------------------- enrollment
    private fun recordClip() {
        val e = engine ?: return
        withMicPermission {
            stopListening()
            recordingClip = true
            setControlsEnabled(false)
            val total = CLIP_SECONDS * e.embedder.sampleRate
            val buf = FloatArray(total)
            var n = 0
            var done = false // touched only on the mic thread
            lateinit var rec: MicRecorder
            rec = MicRecorder(onChunk = { chunk ->
                val take = minOf(chunk.size, total - n)
                if (take > 0) { System.arraycopy(chunk, 0, buf, n, take); n += take }
                if (n >= total && !done) {
                    done = true // further chunks may arrive before stop() takes effect
                    ui.post { rec.stop(); finishClip(buf) }
                }
            }, onError = { msg -> ui.post { recordingClip = false; setControlsEnabled(true); toastDialog("Microphone", msg) } })
            val start = System.currentTimeMillis()
            val tick = object : Runnable {
                override fun run() {
                    if (!recordingClip) return
                    val left = CLIP_SECONDS - (System.currentTimeMillis() - start) / 1000
                    status.text = "Recording… %d s".format(maxOf(0, left))
                    ui.postDelayed(this, 250)
                }
            }
            rec.start()
            ui.post(tick)
        }
    }

    private fun finishClip(clip: FloatArray) {
        recordingClip = false
        setControlsEnabled(true)
        status.text = "Ready"
        val e = engine ?: return
        val q = e.checkEnrollmentClip(clip)
        val gate = e.calibration().minSpeechRatio
        when {
            !q.ok -> enrollInfo.text = "Sample rejected: ${q.errors.joinToString("; ")}. Try again.\n" + pendingText()
            q.speechRatio < gate -> enrollInfo.text =
                "Sample rejected: only %d%% speech. Keep talking for the whole %d s.\n".format((q.speechRatio * 100).toInt(), CLIP_SECONDS) + pendingText()
            else -> {
                pendingClips += clip
                enrollInfo.text = "Sample %d accepted (speech %d%%).\n".format(pendingClips.size, (q.speechRatio * 100).toInt()) + pendingText()
            }
        }
        updateEnrollButtons()
    }

    private fun pendingText() =
        "Samples recorded: ${pendingClips.size} (at least $MIN_CLIPS needed, $RECOMMENDED_CLIPS recommended)"

    private fun saveSpeaker() {
        val e = engine ?: return
        val clips = pendingClips.toList()
        val name = nameInput.text.toString().trim().ifEmpty { null }
        setControlsEnabled(false)
        status.text = "Creating voice profile…"
        worker.execute {
            try {
                val s = e.enroll(clips, name)
                val cons = e.consistency(s)
                ui.post {
                    pendingClips.clear()
                    nameInput.setText("")
                    status.text = "Ready"
                    enrollInfo.text = "Enrolled ${s.display} from ${s.embeddings.size} samples" +
                        (cons?.let { " (consistency %.2f)".format(it) } ?: "") +
                        (if (cons != null && cons < LOW_CONSISTENCY) "\nLow consistency: consider re-recording in a quieter place." else "")
                    setControlsEnabled(true)
                    refreshSpeakers()
                    refreshDiag()
                }
            } catch (t: Throwable) {
                Log.e(TAG, "enroll failed", t)
                ui.post { status.text = "Ready"; setControlsEnabled(true); toastDialog("Enrollment failed", t.message ?: t.toString()) }
            }
        }
    }

    private fun discardClips() {
        pendingClips.clear()
        enrollInfo.text = pendingText()
        updateEnrollButtons()
    }

    private fun confirmDelete(id: String, display: String) {
        AlertDialog.Builder(this)
            .setTitle("Delete $display?")
            .setMessage("The voice profile is removed. Saved recordings stay in the recordings folder.")
            .setPositiveButton("Delete") { _, _ ->
                stopListening()
                worker.execute {
                    engine?.delete(id)
                    ui.post { refreshSpeakers(); refreshDiag() }
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    // -------------------------------------------------------------- diagnostics
    private fun runSelfTest() {
        val e = engine ?: return
        stopListening()
        setControlsEnabled(false)
        diag.text = "Running self-test…"
        worker.execute {
            val text = try { SelfTest.run(applicationContext, e.embedder).report } catch (t: Throwable) { "Self-test error: $t" }
            ui.post { setControlsEnabled(true); refreshDiag(text) }
        }
    }

    private fun refreshDiag(extra: String? = null) {
        val e = engine ?: return
        val cal = e.calibration()
        diag.text = buildString {
            append("Threshold %.3f · %s scoring · %.0f s window · speech gate %d%%\n".format(
                cal.threshold, cal.scoring, cal.windowSec, (cal.minSpeechRatio * 100).toInt()))
            append("Calibration: ${cal.source}${if (cal.calibrated) "" else " (UNCALIBRATED)"}\n")
            append("Model: ${e.embedder.modelInfo.name}, ${e.embedder.modelInfo.embeddingDim}-d, on-device ONNX Runtime\n")
            append("Network: none (app has no INTERNET permission)\n")
            append("Recordings: ${e.recordingsDir().absolutePath}")
            if (extra != null) append("\n\n").append(extra)
        }
    }

    private fun refreshSpeakers() {
        val e = engine ?: return
        speakerList.removeAllViews()
        val speakers = worker.submit<List<Triple<String, String, Int>>> {
            e.db.speakers.map { Triple(it.id, it.display, it.embeddings.size) }
        }.get()
        if (speakers.isEmpty()) {
            speakerList.addView(text("No speakers enrolled yet.", 15f))
            return
        }
        for ((id, display, n) in speakers) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
            row.addView(text("$display · $n samples", 16f), LinearLayout.LayoutParams(0, -2, 1f))
            row.addView(Button(this).apply { text = "Delete"; setOnClickListener { confirmDelete(id, display) } })
            speakerList.addView(row)
        }
    }

    // --------------------------------------------------------------------- misc
    private fun withMicPermission(action: () -> Unit) {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            action()
        } else {
            pendingPermissionAction = action
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_MIC)
        }
    }

    private var pendingPermissionAction: (() -> Unit)? = null

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_MIC) return
        val action = pendingPermissionAction
        pendingPermissionAction = null
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) action?.invoke()
        else toastDialog("Microphone permission needed", "Speaker identification needs the microphone. Audio never leaves the phone.")
    }

    private fun setControlsEnabled(on: Boolean) {
        listenBtn.isEnabled = on
        recordBtn.isEnabled = on
        selfTestBtn.isEnabled = on
        nameInput.isEnabled = on
        if (on) updateEnrollButtons() else { saveBtn.isEnabled = false; discardBtn.isEnabled = false }
    }

    private fun updateEnrollButtons() {
        saveBtn.isEnabled = pendingClips.size >= MIN_CLIPS
        discardBtn.isEnabled = pendingClips.isNotEmpty()
    }

    private fun toastDialog(title: String, msg: String) {
        AlertDialog.Builder(this).setTitle(title).setMessage(msg).setPositiveButton("OK", null).show()
    }

    private fun text(s: String, sp: Float, bold: Boolean = false) = TextView(this).apply {
        text = s
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        if (bold) setTypeface(typeface, Typeface.BOLD)
    }

    private fun heading(s: String) = text(s, 18f, bold = true).apply { setPadding(0, dp(24), 0, dp(8)) }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(16), dp(20), dp(24))
        }
        status = text("", 30f, bold = true).apply { gravity = Gravity.CENTER; setPadding(0, dp(16), 0, dp(8)) }
        detail = text("", 14f).apply { gravity = Gravity.CENTER; minLines = 3 }
        listenBtn = Button(this).apply { text = "Start listening"; setOnClickListener { toggleListening() } }
        root.addView(status); root.addView(detail); root.addView(listenBtn)

        root.addView(heading("Enroll a new speaker"))
        root.addView(text("Record $RECOMMENDED_CLIPS samples of $CLIP_SECONDS s of natural speech in the place you'll use the app.", 14f))
        nameInput = EditText(this).apply { hint = "Name (optional)"; inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS }
        recordBtn = Button(this).apply { text = "Record sample ($CLIP_SECONDS s)"; setOnClickListener { recordClip() } }
        enrollInfo = text(pendingText(), 14f)
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        saveBtn = Button(this).apply { text = "Save speaker"; setOnClickListener { saveSpeaker() } }
        discardBtn = Button(this).apply { text = "Discard samples"; setOnClickListener { discardClips() } }
        row.addView(saveBtn, LinearLayout.LayoutParams(0, -2, 1f)); row.addView(discardBtn, LinearLayout.LayoutParams(0, -2, 1f))
        root.addView(nameInput); root.addView(recordBtn); root.addView(enrollInfo); root.addView(row)

        root.addView(heading("Enrolled speakers"))
        speakerList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(speakerList)

        root.addView(heading("Diagnostics"))
        selfTestBtn = Button(this).apply { text = "Run self-test"; setOnClickListener { runSelfTest() } }
        diag = text("", 12f).apply { setTextIsSelectable(true); typeface = Typeface.MONOSPACE }
        root.addView(selfTestBtn); root.addView(diag)

        val scroll = ScrollView(this).apply { addView(root) }
        // targetSdk >= 35 draws edge-to-edge: keep content clear of the system bars.
        scroll.setOnApplyWindowInsetsListener { v, insets ->
            val (top, bottom) = if (Build.VERSION.SDK_INT >= 30) {
                val b = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
                b.top to b.bottom
            } else {
                @Suppress("DEPRECATION")
                (insets.systemWindowInsetTop to insets.systemWindowInsetBottom)
            }
            v.setPadding(0, top, 0, bottom)
            insets
        }
        scroll.fitsSystemWindows = false
        setContentView(scroll)
        scroll.requestApplyInsets()
    }

    companion object {
        private const val TAG = "SpeakerID"
        private const val REQ_MIC = 1
        private const val CLIP_SECONDS = 6
        private const val MIN_CLIPS = 3
        private const val RECOMMENDED_CLIPS = 5
        private const val HOP_MS = 1000
        private const val LOW_CONSISTENCY = 0.5f
    }
}
