plugins {
    id("com.android.application")
}

// The model, its metadata, the PC calibration and the golden test clips are
// produced (and validated against SpeechBrain) by `python export/export_onnx.py`.
// They are packaged straight from export/build so the app can never ship a
// model that differs from the validated one.
val exportDir = rootProject.file("../export/build")

android {
    namespace = "com.edge.speakerid"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.edge.speakerid"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        // arm64 covers practically all current phones (add "x86_64" to run on the emulator;
        // it adds ~41 MB of ONNX Runtime native code).
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    sourceSets {
        getByName("main") {
            assets.directories.add(exportDir.absolutePath)
        }
    }

    androidResources {
        noCompress += "onnx"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    testOptions {
        unitTests.all {
            // Unit tests read export/build/golden.json (Python reference values).
            it.systemProperty("exportDir", exportDir.absolutePath)
        }
    }
}

val checkExportedModel = tasks.register("checkExportedModel") {
    doLast {
        val required = listOf("ecapa_embedding.onnx", "ecapa_embedding.json", "golden.json")
        val missing = required.filterNot { exportDir.resolve(it).isFile }
        if (missing.isNotEmpty()) {
            throw GradleException(
                "Missing $missing in $exportDir. Run `python export/export_onnx.py` first."
            )
        }
    }
}
tasks.named("preBuild") { dependsOn(checkExportedModel) }

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.31.0")

    testImplementation("junit:junit:4.13.2")
    // Real org.json for JVM unit tests (android.jar only has stubs).
    testImplementation("org.json:json:20260814")
}
