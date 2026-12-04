// ~~~~~~~~~ NP Water AI Video Page ~~~~~~~~
// This page allows users to upload a water image or video, or start a live camera stream, and analyzes the input using the ResNet20 model
// It displays the analysis results, including model confidence, feature map overlays, Grad-CAM visualizations, and channel activation details

// ~~~~~~~~~~~ Dependencies ~~~~~~~~~~~
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { CgDrop } from "react-icons/cg";
import "./videoupload.css";

// ~~~~~~~~~~~ Preliminaries ~~~~~~~~~~~~
const API_BASE_URL =
  process.env.REACT_APP_API_URL || "SECRET"; 
const ANALYSIS_V2_URL =
  `${API_BASE_URL.replace(/\/$/, "")}/api/analyze-water/v2`;
const LIVE_ANALYSIS_INTERVAL_MS = 10_000;
const VIDEO_ANALYSIS_INTERVAL_SECONDS = 10;

// valid file types for upload, need more webm tests
const SUPPORTED_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/bmp",
  "video/mp4",
  "video/webm",
  "video/quicktime",
];

// ~~~~~~~~~~~ Payload ~~~~~~~~~~~~
function Resnet20() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isStartingStream, setIsStartingStream] = useState(false);
  const [lastLiveUpdate, setLastLiveUpdate] = useState(null);
  const liveVideoRef = useRef(null);
  const liveStreamRef = useRef(null);
  const liveTimerRef = useRef(null);
  const liveRequestRef = useRef(null);
  const liveStreamingRef = useRef(false);
  const liveAnalysisInProgressRef = useRef(false);
  const liveSessionRef = useRef(0);
  const videoAnalysisRequestRef = useRef(null);
  const videoAnalysisSessionRef = useRef(0);
  const lastVideoAnalysisBucketRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(
    () => () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    },
    [previewUrl]
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      liveStreamingRef.current = false;
      liveSessionRef.current += 1;
      if (liveTimerRef.current !== null) {
        window.clearTimeout(liveTimerRef.current);
      }
      liveRequestRef.current?.abort();
      videoAnalysisRequestRef.current?.abort();
      liveStreamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  const handleFileChange = (event) => {
    if (isStreaming || isStartingStream) return;
    const file = event.target.files?.[0];
    videoAnalysisSessionRef.current += 1;
    videoAnalysisRequestRef.current?.abort();
    videoAnalysisRequestRef.current = null;
    lastVideoAnalysisBucketRef.current = 0;
    setResult(null);
    setError("");

    if (!file) return;
    if (!SUPPORTED_TYPES.includes(file.type)) {
      setSelectedFile(null);
      setPreviewUrl("");
      setError("Choose a JPEG, PNG, WebP, BMP, MP4, WebM, or MOV file.");
      event.target.value = "";
      return;
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (isStreaming) return;
    if (!selectedFile) {
      setError("Choose an image or video before starting the analysis.");
      return;
    }

    videoAnalysisSessionRef.current += 1;
    videoAnalysisRequestRef.current?.abort();
    videoAnalysisRequestRef.current = null;
    lastVideoAnalysisBucketRef.current = 0;
    setIsLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch(
        ANALYSIS_V2_URL,
        { method: "POST", body: formData }
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "The server could not analyze this file.");
      }
      if (typeof data.potable !== "boolean") {
        throw new Error("The server returned an invalid analysis result.");
      }
      setResult({ ...data, updatedAt: Date.now() });
    } catch (requestError) {
      setError(
        // Extras  since I keep forgetting to start the backend
        requestError instanceof TypeError
          ? `Oopsie Daisy ~ Could not reach the Water AI at ${API_BASE_URL}. 
          Start the Flask backend and check that this page's origin is allowed. (CORS)`
          : requestError.message ||
          "Hey. Could not connect to the Water AI server. Check that the backend is running."
      );
    } finally {
      setIsLoading(false);
    }
  };

  const clearFile = () => {
    videoAnalysisSessionRef.current += 1;
    videoAnalysisRequestRef.current?.abort();
    videoAnalysisRequestRef.current = null;
    lastVideoAnalysisBucketRef.current = 0;
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
    const input = document.getElementById("water-upload-file");
    if (input) input.value = "";
  };

  const analyzeLiveFrame = async (sessionId) => {
    if (!liveStreamingRef.current || sessionId !== liveSessionRef.current) {
      return;
    }
    if (liveAnalysisInProgressRef.current) {
      liveTimerRef.current = window.setTimeout(
        () => analyzeLiveFrame(sessionId),
        250
      );
      return;
    }

    const video = liveVideoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      liveTimerRef.current = window.setTimeout(
        () => analyzeLiveFrame(sessionId),
        250
      );
      return;
    }

    liveAnalysisInProgressRef.current = true;
    const analysisStartedAt = Date.now();
    setIsLoading(true);
    const controller = new AbortController();
    liveRequestRef.current = controller;

    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext("2d");
      if (!context) {
        throw new Error("The browser could not capture a frame from the camera.");
      }
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = await new Promise((resolve, reject) => {
        canvas.toBlob(
          (blob) => {
            if (blob) resolve(blob);
            else reject(new Error("The browser could not encode a camera frame."));
          },
          "image/jpeg",
          0.9
        );
      });

      if (!liveStreamingRef.current || sessionId !== liveSessionRef.current) {
        return;
      }

      const formData = new FormData();
      formData.append("file", frame, "livestream-frame.jpg");
      const response = await fetch(ANALYSIS_V2_URL, {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "The server could not analyze this frame.");
      }
      if (typeof data.potable !== "boolean") {
        throw new Error("The server returned an invalid analysis result.");
      }
      if (liveStreamingRef.current && sessionId === liveSessionRef.current) {
        const updatedAt = Date.now();
        setResult({ ...data, updatedAt });
        setLastLiveUpdate(updatedAt);
        setError("");
      }
    } catch (requestError) {
      if (
        requestError.name !== "AbortError" &&
        liveStreamingRef.current &&
        sessionId === liveSessionRef.current
      ) {
        setError(
          requestError instanceof TypeError
            ? `Could not reach the Water AI at ${API_BASE_URL}. Check that the backend is running and this page's origin is allowed. (CORS)`
            : requestError.message ||
              "The camera frame could not be analyzed."
        );
      }
    } finally {
      liveRequestRef.current = null;
      liveAnalysisInProgressRef.current = false;
      setIsLoading(false);
      if (liveStreamingRef.current && sessionId === liveSessionRef.current) {
        const delay = Math.max(
          0,
          LIVE_ANALYSIS_INTERVAL_MS - (Date.now() - analysisStartedAt)
        );
        liveTimerRef.current = window.setTimeout(
          () => analyzeLiveFrame(sessionId),
          delay
        );
      }
    }
  };

  const analyzeUploadedVideoFrame = async (video, sessionId) => {
    if (
      videoAnalysisRequestRef.current ||
      sessionId !== videoAnalysisSessionRef.current
    ) {
      return;
    }

    const controller = new AbortController();
    videoAnalysisRequestRef.current = controller;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext("2d");
      if (!context) {
        throw new Error("The browser could not capture a frame from the video.");
      }
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = await new Promise((resolve, reject) => {
        canvas.toBlob(
          (blob) => {
            if (blob) resolve(blob);
            else reject(new Error("The browser could not encode a video frame."));
          },
          "image/jpeg",
          0.9
        );
      });

      if (sessionId !== videoAnalysisSessionRef.current) return;

      const formData = new FormData();
      formData.append("file", frame, "video-frame.jpg");
      const response = await fetch(ANALYSIS_V2_URL, {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "The server could not analyze this frame.");
      }
      if (typeof data.potable !== "boolean") {
        throw new Error("The server returned an invalid analysis result.");
      }
      if (
        mountedRef.current &&
        sessionId === videoAnalysisSessionRef.current
      ) {
        const updatedAt = Date.now();
        setResult((currentResult) =>
          currentResult
            ? {
                ...currentResult,
                ...data,
                overlay_url: currentResult.overlay_url,
                gradcam_url: currentResult.gradcam_url,
                updatedAt,
              }
            : currentResult
        );
        setError("");
      }
    } catch (requestError) {
      if (
        requestError.name !== "AbortError" &&
        mountedRef.current &&
        sessionId === videoAnalysisSessionRef.current
      ) {
        setError(
          requestError instanceof TypeError
            ? `Could not reach the Water AI at ${API_BASE_URL}. Check that the backend is running and this page's origin is allowed. (CORS)`
            : requestError.message || "The video frame could not be analyzed."
        );
      }
    } finally {
      if (videoAnalysisRequestRef.current === controller) {
        videoAnalysisRequestRef.current = null;
      }
    }
  };

  const handleUploadedVideoTimeUpdate = (event) => {
    if (
      !selectedFile?.type.startsWith("video/") ||
      isStreaming ||
      !result ||
      videoAnalysisRequestRef.current
    ) {
      return;
    }

    const video = event.currentTarget;
    if (!video.videoWidth || !video.videoHeight) return;
    const bucket = Math.floor(
      video.currentTime / VIDEO_ANALYSIS_INTERVAL_SECONDS
    );
    if (bucket === 0 || bucket <= lastVideoAnalysisBucketRef.current) return;
    lastVideoAnalysisBucketRef.current = bucket;
    analyzeUploadedVideoFrame(video, videoAnalysisSessionRef.current);
  };

  const startLivestream = async () => {
    if (isLoading || isStartingStream || liveStreamingRef.current) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access requires a supported browser on HTTPS or localhost");
      return;
    }

    clearFile();
    setResult(null);
    setLastLiveUpdate(null);
    setError("");
    setIsStartingStream(true);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      liveStreamRef.current = stream;
      const video = liveVideoRef.current;
      if (!video) {
        throw new Error("The camera preview could not be started.");
      }
      video.srcObject = stream;
      await video.play();
      liveStreamingRef.current = true;
      setIsStreaming(true);
      const sessionId = ++liveSessionRef.current;
      analyzeLiveFrame(sessionId);
    } catch (cameraError) {
      liveStreamRef.current?.getTracks().forEach((track) => track.stop());
      liveStreamRef.current = null;
      liveStreamingRef.current = false;
      if (mountedRef.current) {
        setIsStreaming(false);
        if (cameraError.name === "NotAllowedError") {
          setError("Camera access was denied. Allow camera access in your browser and try again.");
        } else if (cameraError.name === "NotFoundError") {
          setError("No camera was found. Connect a camera and try again.");
        } else {
          setError(cameraError.message || "Error; The camera livestream could not be started.");
        }
      }
    } finally {
      if (mountedRef.current) setIsStartingStream(false);
    }
  };

  const stopLivestream = () => {
    liveStreamingRef.current = false;
    liveSessionRef.current += 1;
    if (liveTimerRef.current !== null) {
      window.clearTimeout(liveTimerRef.current);
      liveTimerRef.current = null;
    }
    liveRequestRef.current?.abort();
    liveRequestRef.current = null;
    liveStreamRef.current?.getTracks().forEach((track) => track.stop());
    liveStreamRef.current = null;
    if (liveVideoRef.current) liveVideoRef.current.srcObject = null;
    setIsStreaming(false);
    setIsLoading(false);
  };

  const isVideo = selectedFile?.type.startsWith("video/");
  const mediaLabel = isStreaming
    ? "LIVE CAMERA"
    : isVideo
      ? "VIDEO FOOTAGE"
      : "SOURCE IMAGE";

  return (
    <main className="water-upload-page">
      <header className="water-upload-header">
        <Link className="water-upload-brand" to="/">
          <CgDrop aria-hidden="true" />
          <span>Water Analysis AI</span>
        </Link>
        <span className="water-upload-model">
          RESNET20 ✧ {result?.model || "CNNv2.8"}
        </span>
      </header>

      <section className="water-upload-content">
        <div className="water-upload-intro">
          <span className="water-upload-eyebrow">COMPUTER VISION ANALYSIS</span>
          <h1>Water AI</h1>
          <p>
            ResNet20 classifies water samples and displays Grad-CAM overlays
            showing regions that influenced its prediction.
            Upload a water image or video, or start a livestream. 
            Live camera
            analysis refreshes the prediction and Grad-CAM about every 10 seconds.
            During uploaded-video playback, the decision and class saliency
            refresh every 10 seconds of footage.
          </p>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="water-upload-frames water-upload-frames-v2">
            <section className="water-upload-frame">
              <div className="water-upload-frame-heading">
                <span><i className="water-upload-dot" />Video Input</span>
                <span>{mediaLabel}</span>
              </div>

              <div className="water-upload-media">
                <video
                  ref={liveVideoRef}
                  className="water-upload-preview"
                  autoPlay
                  muted
                  playsInline
                  hidden={!isStreaming}
                  aria-label="Live camera preview"
                />
                {!isStreaming && previewUrl ? (
                  isVideo ? (
                    <video
                      className="water-upload-preview"
                      src={previewUrl}
                      controls
                      playsInline
                      aria-label="Uploaded source video"
                      onTimeUpdate={handleUploadedVideoTimeUpdate}
                      onSeeking={(event) => {
                        videoAnalysisSessionRef.current += 1;
                        videoAnalysisRequestRef.current?.abort();
                        videoAnalysisRequestRef.current = null;
                        lastVideoAnalysisBucketRef.current = Math.max(
                          0,
                          Math.floor(
                            event.currentTarget.currentTime /
                              VIDEO_ANALYSIS_INTERVAL_SECONDS
                          ) - 1
                        );
                      }}
                    />
                  ) : (
                    <img
                      className="water-upload-preview"
                      src={previewUrl}
                      alt="Uploaded water sample"
                    />
                  )
                ) : !isStreaming ? (
                  <div className="water-upload-empty">
                    <span className="water-upload-empty-icon"><CgDrop /></span>
                    <span>Your image or video will appear here</span>
                    <small>JPEG ~ PNG ~ WEBP ~ MP4 ~ WEBM ~ MOV</small>
                  </div>
                ) : null}
              </div>
            </section>

            
            <section className="water-upload-frame water-upload-activation-frame">
              <div className="water-upload-frame-heading">
                <span><i className="water-upload-dot water-upload-dot-ai" />Activation Details</span>
                <span>TOP 9 CHANNELS</span>
              </div>
              <div className="water-upload-activations">
                {result?.feature_activations ? (
                  <>
                    <div
                      className="water-upload-activation-chart"
                      role="list"
                      aria-label="Relative activation strength for nine ResNet channels"
                    >
                      {result.feature_activations.map((item) => (
                        <div
                          className="water-upload-activation-row"
                          key={item.channel}
                          role="listitem"
                          aria-label={`ResNet channel ${item.channel}: pooled activation ${item.activation}, ${item.relative}% of strongest channel`}
                        >
                          <span className="water-upload-activation-label">
                            CH {String(item.channel).padStart(3, "0")}
                          </span>
                          <span className="water-upload-activation-track">
                            <span
                              className="water-upload-activation-bar"
                              style={{ width: `${item.relative}%` }}
                            />
                          </span>
                          <span className="water-upload-activation-value">
                            {item.relative.toFixed(0)}%
                          </span>
                        </div>
                      ))}
                    </div>
                    <p className="water-upload-activation-note">
                      Relative channel activation strength
                    </p>
                  </>
                ) : (
                  <div className="water-upload-saliency-empty">
                    {isLoading
                      ? "Calculating channel activation details…"
                      : "Channel activation details will appear here."}
                  </div>
                )}
              </div>
            </section>

            <section className="water-upload-frame water-upload-saliency-frame">
              <div className="water-upload-frame-heading">
                <span><i className="water-upload-dot water-upload-dot-ai" />Class Gradients</span>
                <span>CLASS SALIENCY</span>
              </div>
              <div className="water-upload-saliency-content">
                {result?.class_saliency_tiles ? (
                  <>
                    <img
                      key={result.updatedAt}
                      src={result.class_saliency_tiles}
                      alt="Nine channel-specific saliency overlays on the video stream where green shows regions supporting potable and 
                      red shows regions supporting not potable"
                    />
                    <div className="water-upload-saliency-legend">
                      <span><i className="water-upload-saliency-green" />Regions with features Associated with Potable Water</span>
                      <span><i className="water-upload-saliency-red" />Regions with features associated with Non potable water</span>
                    </div>
                  </>
                ) : (
                  <div className="water-upload-saliency-empty">
                    {isLoading
                      ? "Calculating class-specific feature overlays…"
                      : "Green and red class-specific feature overlays will appear here."}
                  </div>
                )}
              </div>
            </section>

            <section className="water-upload-frame">
              <div className="water-upload-frame-heading">
                <span><i className="water-upload-dot water-upload-dot-ai" />Feature Map</span>
                <span>CHANNEL-MEAN OVERLAY</span>
              </div>
              <div className="water-upload-media">
                {result?.overlay_url ? (
                  <video
                    className="water-upload-preview"
                    src={result.overlay_url}
                    controls
                    playsInline
                    aria-label="Video with ResNet20 feature map overlay"
                  />
                ) : result?.overlay_image ? (
                  <img
                    key={result.updatedAt}
                    className="water-upload-preview"
                    src={result.overlay_image}
                    alt="Water sample with ResNet20 feature map overlay"
                  />
                ) : (
                  <div className="water-upload-empty water-upload-empty-model">
                    <span className="water-upload-scan" aria-hidden="true" />
                    <span>
                      {isLoading
                        ? "Mapping visual features…"
                        : "The feature map will appear here"}
                    </span>
                    <small>RESNET ACTIVATIONS</small>
                  </div>
                )}
              </div>
            </section>

            <section className="water-upload-frame water-upload-gradcam-frame">
              <div className="water-upload-frame-heading">
                <span><i className="water-upload-dot water-upload-dot-ai" />Grad-CAM</span>
                <span>PREDICTED CLASS</span>
              </div>
              <div className="water-upload-media">
                {result?.gradcam_url ? (
                  <video
                    className="water-upload-preview"
                    src={result.gradcam_url}
                    controls
                    playsInline
                    aria-label="Video with Grad-CAM overlay for the predicted class"
                  />
                ) : result?.gradcam_image ? (
                  <img
                    key={result.updatedAt}
                    className="water-upload-preview"
                    src={result.gradcam_image}
                    alt="Grad-CAM overlay for the model's predicted class"
                  />
                ) : (
                  <div className="water-upload-empty water-upload-empty-model">
                    <span>
                      {isLoading
                        ? "Generating predicted-class Grad-CAM…"
                        : "The predicted-class Grad-CAM will appear here"}
                    </span>
                  </div>
                )}
              </div>
            </section>
          </div>


          <div className="water-upload-live-controls">
            <div className="water-upload-live-info">
              <span className="water-upload-live-label">LIVE CAMERA ANALYSIS</span>
              <span className="water-upload-live-status" role="status">
                {isStreaming
                  ? isLoading
                    ? "Analyzing a live frame…"
                    : lastLiveUpdate
                      ? `Last prediction and saliency update: ${new Date(lastLiveUpdate).toLocaleTimeString()} ~ refreshes about every 10 seconds`
                      : "Livestream active ~ first analysis in progress"
                  : "Allow camera access to analyze a live view"}
              </span>
            </div>
            <div className="water-upload-live-buttons">
              <button
                className="water-upload-live-play"
                type="button"
                onClick={startLivestream}
                disabled={isStreaming || isLoading || isStartingStream}
              >
                {isStartingStream ? "Starting camera…" : "Play livestream"}
              </button>
              <button
                className="water-upload-live-stop"
                type="button"
                onClick={stopLivestream}
                disabled={!isStreaming}
              >
                Stop
              </button>
            </div>
          </div>

          <div className="water-upload-controls">
            <div className="water-upload-file-info">
              <label
                className="water-upload-choose"
                htmlFor="water-upload-file"
                aria-disabled={isStreaming || isLoading || isStartingStream}
              >
                <span aria-hidden="true">＋</span> Choose file
              </label>
              <input
                className="water-upload-input"
                id="water-upload-file"
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp,video/mp4,video/webm,video/quicktime"
                onChange={handleFileChange}
                disabled={isStreaming || isLoading || isStartingStream}
              />
              {selectedFile ? (
                <span className="water-upload-filename" title={selectedFile.name}>
                  {selectedFile.name}
                  <small>{(selectedFile.size / (1024 * 1024)).toFixed(1)} MB</small>
                </span>
              ) : (
                <span className="water-upload-hint">
                  Up to 100 MB ~ Video up to 2 minutes (at a time)
                </span>
              )}
              {selectedFile && (
                <button
                  className="water-upload-clear"
                  type="button"
                  onClick={clearFile}
                  aria-label="Remove selected file"
                >
                  Remove
                </button>
              )}
            </div>
            <button
              className="water-upload-submit"
              type="submit"
              disabled={
                !selectedFile || isLoading || isStreaming || isStartingStream
              }
            >
              {isLoading ? (
                <>
                  <span className="water-upload-spinner" />
                  {isVideo ? "Analyzing video…" : "Analyzing"}
                </>
              ) : (
                <>Analyze sample <span aria-hidden="true">↗</span></>
              )}
            </button>
          </div>
        </form>

        {error && (
          <div className="water-upload-message water-upload-error" role="alert">
            {error}
          </div>
        )}

        {result && (
          <section
            className={`water-upload-result ${
              result.potable ? "water-upload-result-safe" : "water-upload-result-unsafe"
            }`}
            aria-live="polite"
          >
            <div>
              <span className="water-upload-eyebrow">ANALYSIS RESULT</span>
              <h2>{result.potable ? "Appears potable" : "May not be potable"}</h2>
              <p>
                {result.potable
                  ? "The model classified this sample as potable."
                  : "The model classified this sample as not potable."}
              </p>
            </div>
            <div className="water-upload-result-meta">
              <span>MODEL CONFIDENCE</span>
              <strong>{(result.confidence * 100).toFixed(1)}%</strong>
              <small>{result.model}</small>
              <small>Updated {new Date(result.updatedAt).toLocaleTimeString()}</small>
            </div>
          </section>
        )}

        <p className="water-upload-disclaimer">
          Please note: the Water AI is not a laboratory water-quality test. It cannot detect chemical features. It can be used a prescreening technology for visual analysis
        </p>
      </section>
    </main>
  );
}

export default Resnet20;
