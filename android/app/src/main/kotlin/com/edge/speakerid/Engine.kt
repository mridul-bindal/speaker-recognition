package com.edge.speakerid

import android.content.Context
import android.util.Log
import com.edge.speakerid.core.AudioQuality
import com.edge.speakerid.core.Calibration
import com.edge.speakerid.core.Identifier
import com.edge.speakerid.core.Speaker
import com.edge.speakerid.core.SpeakerDb
import com.edge.speakerid.core.StoreException
import com.edge.speakerid.core.Vectors
import com.edge.speakerid.core.Wav
import org.json.JSONObject
import java.io.File

/**
 * App-level state: model, speaker database, calibration. All methods must be
 * called from the single worker thread (see MainActivity).
 */
class Engine(private val context: Context) : AutoCloseable {
    val embedder = Embedder(context)
    val dbFile = File(context.filesDir, "speakers.json")
    var loadWarning: String? = null
        private set
    var db: SpeakerDb = openDb()
        private set

    /** Operating point shipped with the app (from the PC calibration). */
    private val shippedCalibration: Calibration? = try {
        context.assets.open("calibration.json").bufferedReader().use {
            Calibration.fromJson(JSONObject(it.readText()), "PC calibration (bundled)")
        }
    } catch (e: Exception) {
        null
    }

    private fun openDb(): SpeakerDb = try {
        SpeakerDb.load(dbFile, embedder.modelInfo)
    } catch (e: StoreException) {
        // Never silently overwrite user data: keep the unreadable file aside.
        val backup = File(dbFile.parentFile, "speakers.unreadable-${System.currentTimeMillis()}.json")
        dbFile.renameTo(backup)
        loadWarning = "Speaker database could not be loaded (${e.message}); moved to ${backup.name}"
        Log.e(TAG, loadWarning!!)
        SpeakerDb(embedder.modelInfo)
    }

    /** Calibration stored in the DB (recalibrated for this phone) wins over the bundled one. */
    fun calibration(): Calibration =
        db.settings.optJSONObject("calibration")?.let { Calibration.fromJson(it, "speaker database") }
            ?: shippedCalibration ?: Calibration.UNCALIBRATED

    fun identifier() = Identifier(db.speakers.toList(), calibration())

    fun checkEnrollmentClip(clip: FloatArray): AudioQuality.Report =
        AudioQuality.check(clip, minSpeechRatio = calibration().minSpeechRatio)

    /** Embed the clips, store the speaker and keep the WAVs for later re-calibration on the PC. */
    fun enroll(clips: List<FloatArray>, name: String?): Speaker {
        require(clips.isNotEmpty())
        val embs = clips.map { embedder.embed(it) }
        val speaker = db.addSpeaker(embs, clips.indices.map { "phone:sample_${it + 1}" }, name)
        val folder = File(recordingsDir(), folderName(speaker))
        clips.forEachIndexed { i, c ->
            try {
                Wav.write(File(folder, "sample_${i + 1}.wav"), c, embedder.sampleRate)
                speaker.sources[i] = "recordings/${folder.name}/sample_${i + 1}.wav"
            } catch (e: Exception) {
                Log.w(TAG, "could not save recording", e)
            }
        }
        db.save(dbFile)
        return speaker
    }

    fun delete(id: String): Speaker = db.remove(id).also { db.save(dbFile) }

    fun consistency(s: Speaker): Float? = Vectors.meanPairwise(s.embeddings)

    /** Readable by USB / file manager: Android/data/com.edge.speakerid/files/recordings. */
    fun recordingsDir(): File = File(context.getExternalFilesDir(null) ?: context.filesDir, "recordings")

    private fun folderName(s: Speaker): String {
        val n = s.name?.replace(Regex("[^A-Za-z0-9_-]+"), "_")?.trim('_')
        return if (n.isNullOrEmpty()) s.id else "${s.id}_$n"
    }

    override fun close() = embedder.close()

    companion object {
        private const val TAG = "Engine"
    }
}
