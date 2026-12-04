import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import Resnet20 from "./videouploadv2";

jest.mock("react-router-dom", () => ({ Link: "a" }), { virtual: true });
jest.setTimeout(15_000);

const cameraTrack = { stop: jest.fn() };
const cameraStream = { getTracks: () => [cameraTrack] };

beforeEach(() => {
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: jest.fn().mockResolvedValue(cameraStream) },
  });
  Object.defineProperty(HTMLMediaElement.prototype, "play", {
    configurable: true,
    value: jest.fn().mockResolvedValue(),
  });
  Object.defineProperty(HTMLVideoElement.prototype, "readyState", {
    configurable: true,
    get: () => 2,
  });
  Object.defineProperty(HTMLVideoElement.prototype, "videoWidth", {
    configurable: true,
    get: () => 640,
  });
  Object.defineProperty(HTMLVideoElement.prototype, "videoHeight", {
    configurable: true,
    get: () => 480,
  });
  Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
    configurable: true,
    value: jest.fn(() => ({ drawImage: jest.fn() })),
  });
  Object.defineProperty(HTMLCanvasElement.prototype, "toBlob", {
    configurable: true,
    value: jest.fn((callback) =>
      callback(new Blob(["frame"], { type: "image/jpeg" }))
    ),
  });
  global.fetch = jest
    .fn()
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        potable: true,
        confidence: 0.9,
        model: "CNNv2.7",
        overlay_image: "data:image/png;base64,overlay-one",
        gradcam_image: "data:image/png;base64,gradcam-one",
        feature_activations: [],
        class_saliency_tiles: "data:image/jpeg;base64,saliency-one",
      }),
    })
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        potable: false,
        confidence: 0.8,
        model: "CNNv2.7",
        overlay_image: "data:image/png;base64,overlay-two",
        gradcam_image: "data:image/png;base64,gradcam-two",
        feature_activations: [],
        class_saliency_tiles: "data:image/jpeg;base64,saliency-two",
      }),
    });
});

test("analyzes live frames and stops the camera when requested", async () => {
  render(<Resnet20 />);

  expect(screen.getByText("Video Input")).toBeInTheDocument();
  expect(screen.getByText("Activation Details")).toBeInTheDocument();
  expect(screen.getByText("Class Gradients")).toBeInTheDocument();
  expect(screen.getByText("Feature Map")).toBeInTheDocument();
  expect(screen.getByText("Grad-CAM")).toBeInTheDocument();
  expect(screen.queryByText("Feature Activation")).not.toBeInTheDocument();

  await userEvent.click(screen.getByRole("button", { name: "Play livestream" }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(1));

  expect(global.fetch).toHaveBeenCalledWith(
    expect.stringContaining("/api/analyze-water/v2"),
    expect.objectContaining({ method: "POST" })
  );
  expect(await screen.findByRole("heading", { name: "Appears potable" }))
    .toBeInTheDocument();
  expect(screen.getByAltText(/Nine channel-specific saliency overlays/))
    .toHaveAttribute("src", "data:image/jpeg;base64,saliency-one");
  expect(screen.getByAltText("Grad-CAM overlay for the model's predicted class"))
    .toHaveAttribute("src", "data:image/png;base64,gradcam-one");

  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(2), {
    timeout: 15_000,
    interval: 100,
  });
  expect(await screen.findByRole("heading", { name: "May not be potable" }))
    .toBeInTheDocument();
  expect(screen.getByAltText(/Nine channel-specific saliency overlays/))
    .toHaveAttribute("src", "data:image/jpeg;base64,saliency-two");
  expect(screen.getByAltText("Grad-CAM overlay for the model's predicted class"))
    .toHaveAttribute("src", "data:image/png;base64,gradcam-two");
  expect(screen.getByRole("status"))
    .toHaveTextContent(/refreshes about every 10 seconds/i);

  await userEvent.click(screen.getByRole("button", { name: "Stop" }));
  expect(cameraTrack.stop).toHaveBeenCalledTimes(1);
});

test("refreshes the decision and class saliency every 10 seconds of video", async () => {
  Object.defineProperty(URL, "createObjectURL", {
    configurable: true,
    value: jest.fn(() => "blob:sample-video"),
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    configurable: true,
    value: jest.fn(),
  });
  global.fetch = jest
    .fn()
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        potable: true,
        confidence: 0.9,
        model: "CNNv2.7",
        overlay_url: "http://localhost/overlay.webm",
        gradcam_url: "http://localhost/gradcam.webm",
        class_saliency_tiles: "data:image/jpeg;base64,saliency-initial",
      }),
    })
    .mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        potable: false,
        confidence: 0.8,
        model: "CNNv2.7",
        overlay_image: "data:image/png;base64,overlay-frame",
        gradcam_image: "data:image/png;base64,gradcam-frame",
        class_saliency_tiles: "data:image/jpeg;base64,saliency-updated",
      }),
    });

  render(<Resnet20 />);
  const fileInput = document.getElementById("water-upload-file");
  await userEvent.upload(
    fileInput,
    new File(["video"], "sample.mp4", { type: "video/mp4" })
  );
  await userEvent.click(screen.getByRole("button", { name: /Analyze sample/ }));
  expect(await screen.findByRole("heading", { name: "Appears potable" }))
    .toBeInTheDocument();

  const video = screen.getByLabelText("Uploaded source video");
  Object.defineProperty(video, "currentTime", { configurable: true, value: 10 });
  fireEvent.timeUpdate(video);

  expect(await screen.findByRole("heading", { name: "May not be potable" }))
    .toBeInTheDocument();
  expect(screen.getByAltText(/Nine channel-specific saliency overlays/))
    .toHaveAttribute("src", "data:image/jpeg;base64,saliency-updated");
  expect(global.fetch).toHaveBeenCalledTimes(2);
  expect(global.fetch.mock.calls[1][1].body.get("file").name)
    .toBe("video-frame.jpg");
});
