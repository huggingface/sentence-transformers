from __future__ import annotations

import numpy as np
import pytest
import torch
from jinja2 import Environment, TemplateError
from PIL import Image
from transformers.video_utils import make_batched_videos

from sentence_transformers.base.modality import (
    InputFormatter,
    _is_non_text_pair,
    infer_batch_modality,
    infer_modality,
    is_audio_url_or_path,
    is_image_url_or_path,
    is_video_url_or_path,
)
from sentence_transformers.base.modality_types import MODALITY_TO_PROCESSOR_ARG
from tests.utils import GENERIC_INSTRUCT_TEMPLATE, RERANKER_TEMPLATE


class TestIsImageUrlOrPath:
    def test_https_jpg(self):
        assert is_image_url_or_path("https://example.com/photo.jpg") is True

    def test_https_with_query_params(self):
        assert is_image_url_or_path("https://cdn.example.com/photo.jpg?width=200&token=abc") is True

    def test_https_with_fragment(self):
        assert is_image_url_or_path("https://example.com/photo.png#section") is True

    def test_http_url(self):
        assert is_image_url_or_path("http://example.com/photo.webp") is True

    def test_data_uri(self):
        assert is_image_url_or_path("data:image/png;base64,iVBOR") is True

    def test_plain_text_not_image(self):
        assert is_image_url_or_path("hello world") is False

    def test_url_without_image_extension(self):
        assert is_image_url_or_path("https://example.com/page.html") is False

    def test_local_file_exists(self, tmp_path):
        img_file = tmp_path / "test.jpg"
        img_file.write_text("fake image")
        assert is_image_url_or_path(str(img_file)) is True

    def test_local_file_not_exists(self):
        assert is_image_url_or_path("/nonexistent/path/photo.jpg") is False

    def test_empty_string(self):
        assert is_image_url_or_path("") is False

    def test_case_insensitive_extension(self):
        assert is_image_url_or_path("https://example.com/PHOTO.JPG") is True

    def test_url_with_spaces_not_image(self):
        assert is_image_url_or_path("https://example.com/photo.jpg this is a sentence") is False

    def test_malformed_url_crash(self):
        """Malformed URLs (e.g. containing unclosed brackets) should not crash."""
        assert is_image_url_or_path("https://[[ooga-booga<<<<") is False
        assert is_image_url_or_path("https://www.google.com)[google.com]") is False


class TestIsVideoUrlOrPath:
    def test_https_mp4(self):
        assert is_video_url_or_path("https://example.com/video.mp4") is True

    def test_https_with_query_params(self):
        assert is_video_url_or_path("https://cdn.example.com/clip.mp4?token=abc") is True

    def test_youtube_www(self):
        assert is_video_url_or_path("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True

    def test_youtube_short(self):
        assert is_video_url_or_path("https://youtu.be/dQw4w9WgXcQ") is True

    def test_youtube_mobile(self):
        assert is_video_url_or_path("https://m.youtube.com/watch?v=dQw4w9WgXcQ") is True

    def test_plain_text_not_video(self):
        assert is_video_url_or_path("hello world") is False

    def test_empty_string(self):
        assert is_video_url_or_path("") is False

    def test_youtube_url_with_spaces_not_video(self):
        # Text that starts with a YouTube URL but contains spaces (i.e. is really a sentence)
        text = "http://youtu.be/YYPc7CRL39o - Love Song, The Butterflys sing You Are So Beautiful"
        assert is_video_url_or_path(text) is False

    def test_video_url_with_spaces_not_video(self):
        assert is_video_url_or_path("https://example.com/video.mp4 some extra text") is False

    def test_malformed_url_crash(self):
        """Malformed URLs (e.g. containing unclosed brackets) should not crash."""
        assert is_video_url_or_path("https://[[ooga-booga<<<<") is False
        assert is_video_url_or_path("https://www.google.com)[google.com]") is False


class TestIsAudioUrlOrPath:
    def test_https_mp3(self):
        assert is_audio_url_or_path("https://example.com/clip.mp3") is True

    def test_https_with_query_params(self):
        assert is_audio_url_or_path("https://cdn.example.com/clip.wav?token=abc") is True

    def test_plain_text_not_audio(self):
        assert is_audio_url_or_path("hello world") is False

    def test_empty_string(self):
        assert is_audio_url_or_path("") is False

    def test_local_file_exists(self, tmp_path):
        audio_file = tmp_path / "test.mp3"
        audio_file.write_text("fake audio")
        assert is_audio_url_or_path(str(audio_file)) is True

    def test_audio_url_with_spaces_not_audio(self):
        assert is_audio_url_or_path("https://example.com/clip.mp3 some description") is False

    def test_malformed_url_crash(self):
        """Malformed URLs (e.g. containing unclosed brackets) should not crash."""
        assert is_audio_url_or_path("https://[[ooga-booga<<<<") is False
        assert is_audio_url_or_path("https://www.google.com)[google.com]") is False


class TestInferModality:
    @pytest.mark.parametrize("plural", ["images", "videos", "audios", "texts"])
    def test_plural_keys_rejected_without_mutating_input(self, plural):
        sample = {plural: ["a", "b"]}
        with pytest.raises(ValueError, match="unrecognized modality keys"):
            infer_modality(sample)
        assert sample == {plural: ["a", "b"]}

    def test_plain_text(self):
        assert infer_modality("hello world") == "text"

    def test_text_pair_tuple(self):
        assert infer_modality(("query", "document")) == "text"

    def test_text_pair_list(self):
        assert infer_modality(["query", "document"]) == "text"

    def test_image_https_url(self):
        assert infer_modality("https://example.com/photo.jpg") == "image"

    def test_audio_https_url(self):
        assert infer_modality("https://example.com/clip.mp3") == "audio"

    def test_video_https_url(self):
        assert infer_modality("https://example.com/video.mp4") == "video"

    def test_malformed_url_does_not_crash(self):
        """Malformed URLs like bare brackets should return text instead of crashing."""
        assert infer_modality("https://[[ooga-booga<<<<") == "text"
        assert infer_modality("https://www.google.com)[google.com]") == "text"

    def test_pil_image(self):
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        assert infer_modality(img) == "image"

    def test_ndarray_1d_is_audio(self):
        assert infer_modality(np.zeros(16000)) == "audio"

    def test_ndarray_2d_is_audio(self):
        assert infer_modality(np.zeros((2, 16000))) == "audio"

    def test_ndarray_3d_is_image(self):
        assert infer_modality(np.zeros((224, 224, 3))) == "image"

    def test_ndarray_4d_is_video(self):
        assert infer_modality(np.zeros((8, 3, 224, 224))) == "video"

    def test_ndarray_5d_is_video(self):
        assert infer_modality(np.zeros((1, 8, 3, 224, 224))) == "video"

    def test_tensor_1d_is_audio(self):
        assert infer_modality(torch.zeros(16000)) == "audio"

    def test_tensor_3d_is_image(self):
        assert infer_modality(torch.zeros(3, 224, 224)) == "image"

    def test_tensor_4d_is_video(self):
        assert infer_modality(torch.zeros(8, 3, 224, 224)) == "video"

    def test_dict_chat_message(self):
        msg = {"role": "user", "content": "hello"}
        assert infer_modality(msg) == "message"

    def test_list_of_chat_messages(self):
        msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        assert infer_modality(msgs) == "message"

    def test_dict_audio_dataset_format(self):
        audio = {"array": np.zeros(16000), "sampling_rate": 16000}
        assert infer_modality(audio) == "audio"

    def test_dict_video_with_metadata(self):
        video = {"array": np.zeros((8, 3, 224, 224)), "video_metadata": {"fps": 30}}
        assert infer_modality(video) == "video"

    def test_dict_array_without_sampling_rate_raises(self):
        with pytest.raises(ValueError, match="must also include 'sampling_rate'.*or 'video_metadata'"):
            infer_modality({"array": np.zeros(16000)})

    def test_dict_array_without_video_metadata_raises(self):
        with pytest.raises(ValueError, match="must also include 'sampling_rate'.*or 'video_metadata'"):
            infer_modality({"array": np.zeros((8, 3, 224, 224))})

    def test_multimodal_dict_returns_sorted_tuple(self):
        # Keys in insertion order: image before text, must still return sorted tuple
        sample = {"image": "cat.jpg", "text": "a photo"}
        assert infer_modality(sample) == ("image", "text")

    def test_multimodal_dict_sorting_is_consistent(self):
        # Both orderings should produce the same modality tuple
        sample_a = {"text": "a photo", "image": "cat.jpg"}
        sample_b = {"image": "cat.jpg", "text": "a photo"}
        assert infer_modality(sample_a) == infer_modality(sample_b)

    def test_single_key_multimodal_dict_collapses_to_bare_modality(self):
        # A 1-key multimodal dict should be equivalent to a raw value of that modality.
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        assert infer_modality({"image": img}) == "image"
        assert infer_modality({"text": "hello"}) == "text"
        assert infer_modality({"audio": np.zeros(16000)}) == "audio"
        assert infer_modality({"video": np.zeros((8, 3, 224, 224))}) == "video"

    def test_unrecognized_modality_key_raises_without_metadata_hint(self):
        # A genuinely unknown key reports the invalid key and the valid modality keys, and does not
        # add the array-dict hint (which is reserved for the video_metadata/sampling_rate mistake).
        with pytest.raises(ValueError) as exc_info:
            infer_modality({"image": "cat.jpg", "foo": 1})
        message = str(exc_info.value)
        assert "unrecognized modality keys" in message
        assert "'foo'" in message
        assert "To attach" not in message

    def test_unrecognized_modality_keys_of_mixed_types_still_raise_valueerror(self):
        # The reported keys are sorted for deterministic output, but keys of mixed types are not
        # mutually comparable, so a plain sort would raise TypeError and mask the actionable error.
        with pytest.raises(ValueError, match="unrecognized modality keys"):
            infer_modality({"image": "cat.jpg", "foo": 1, 0: 2})

    def test_dict_array_with_mixed_key_types_still_raises_valueerror(self):
        # As above, for the sibling 'array' error that also sorts the reported keys.
        with pytest.raises(ValueError, match="must also include 'sampling_rate'"):
            infer_modality({"array": np.zeros(16000), 0: 2})

    def test_sibling_video_metadata_key_hints_array_form(self):
        # video_metadata as a sibling key is a common mistake (issue #3864): the error should name the
        # offending key and point to the {"video": {"array": ..., "video_metadata": ...}} form.
        with pytest.raises(ValueError) as exc_info:
            infer_modality({"video": np.zeros((8, 3, 224, 224)), "video_metadata": {"fps": 30}})
        message = str(exc_info.value)
        assert "['video_metadata']" in message
        assert '{"video": {"array": frames, "video_metadata"' in message
        assert 'processing_kwargs={"video": {"do_sample_frames": False}}' in message

    def test_sibling_sampling_rate_key_hints_array_form(self):
        # As above for audio. Hints are picked per modality, so it must not recite the video form.
        with pytest.raises(ValueError) as exc_info:
            infer_modality({"audio": np.zeros(16000), "sampling_rate": 16000})
        message = str(exc_info.value)
        assert "['sampling_rate']" in message
        assert '{"audio": {"array": waveform, "sampling_rate": 16000}}' in message
        assert "video_metadata" not in message

    def test_both_sibling_metadata_keys_hint_both_forms(self):
        # Neither modality wins arbitrarily: a sample carrying both mistakes gets both hints.
        with pytest.raises(ValueError) as exc_info:
            infer_modality(
                {
                    "audio": np.zeros(16000),
                    "sampling_rate": 16000,
                    "video": np.zeros((8, 3, 224, 224)),
                    "video_metadata": {"fps": 30},
                }
            )
        message = str(exc_info.value)
        assert "['sampling_rate', 'video_metadata']" in message
        assert '{"video": {"array": frames, "video_metadata"' in message
        assert '{"audio": {"array": waveform, "sampling_rate": 16000}}' in message

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported input type"):
            infer_modality(12345)

    def test_tensor_bad_ndim_raises(self):
        with pytest.raises(ValueError, match="Unsupported tensor dimensionality"):
            infer_modality(torch.zeros(2, 3, 4, 5, 6, 7))

    def test_image_url_falls_back_to_text_when_unsupported(self):
        assert infer_modality("https://example.com/photo.jpg", supported_modalities=["text"]) == "text"

    def test_video_url_falls_back_to_text_when_unsupported(self):
        assert infer_modality("https://youtu.be/dQw4w9WgXcQ", supported_modalities=["text"]) == "text"

    def test_audio_url_falls_back_to_text_when_unsupported(self):
        assert infer_modality("https://example.com/clip.mp3", supported_modalities=["text"]) == "text"

    def test_image_url_detected_when_supported(self):
        assert infer_modality("https://example.com/photo.jpg", supported_modalities=["text", "image"]) == "image"

    def test_video_url_detected_when_supported(self):
        assert infer_modality("https://youtu.be/dQw4w9WgXcQ", supported_modalities=["text", "video"]) == "video"

    def test_pil_image_not_affected_by_supported_modalities(self):
        """Non-string inputs are unambiguous and should not be overridden by supported_modalities."""
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        assert infer_modality(img, supported_modalities=["text"]) == "image"

    def test_ndarray_not_affected_by_supported_modalities(self):
        """Non-string inputs are unambiguous and should not be overridden by supported_modalities."""
        assert infer_modality(np.zeros(16000), supported_modalities=["text"]) == "audio"
        assert infer_modality(np.zeros((224, 224, 3)), supported_modalities=["text"]) == "image"
        assert infer_modality(np.zeros((8, 3, 224, 224)), supported_modalities=["text"]) == "video"

    def test_audio_url_detected_when_supported(self):
        assert infer_modality("https://example.com/clip.mp3", supported_modalities=["text", "audio"]) == "audio"

    def test_youtube_url_with_trailing_text_is_text(self):
        """The exact case from the bug report: a YouTube URL followed by a description."""
        text = (
            "http://youtu.be/YYPc7CRL39o - Love Song, The Butterflys sing You Are So Beautiful "
            "by Joe Cocker featuring singer/ songwriter Justin Nelson."
        )
        assert infer_modality(text) == "text"

    def test_data_uri_not_affected_by_space_check(self):
        """data: URIs bypass the URL space check and should still be detected as images."""
        assert infer_modality("data:image/png;base64,iVBOR") == "image"

    def test_url_with_encoded_spaces_still_detected(self):
        """URLs with %20 (encoded spaces) are valid and should still be detected."""
        assert infer_modality("https://example.com/my%20photo.jpg") == "image"
        assert infer_modality("https://example.com/my%20video.mp4") == "video"
        assert infer_modality("https://example.com/my%20clip.mp3") == "audio"


class TestInferBatchModality:
    def test_homogeneous_text(self):
        assert infer_batch_modality(["hello", "world"]) == "text"

    def test_homogeneous_images_ndarray(self):
        batch = [np.zeros((224, 224, 3)), np.zeros((224, 224, 3))]
        assert infer_batch_modality(batch) == "image"

    def test_homogeneous_audio_ndarray(self):
        batch = [np.zeros(16000), np.zeros(16000)]
        assert infer_batch_modality(batch) == "audio"

    def test_mixed_text_and_image_returns_message(self):
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        batch = ["some text", img]
        assert infer_batch_modality(batch) == "message"

    def test_mixed_text_and_audio_returns_message(self):
        batch = ["some text", np.zeros(16000)]
        assert infer_batch_modality(batch) == "message"

    def test_homogeneous_multimodal_dicts(self):
        batch = [
            {"image": "cat.jpg", "text": "a cat"},
            {"image": "dog.jpg", "text": "a dog"},
        ]
        assert infer_batch_modality(batch) == ("image", "text")

    def test_single_item_batch(self):
        assert infer_batch_modality(["hello"]) == "text"

    def test_video_url_in_text_batch_stays_text_when_unsupported(self):
        """A batch of texts with one video URL should remain 'text' if video is not supported."""
        batch = ["hello world", "https://youtu.be/dQw4w9WgXcQ", "another text"]
        assert infer_batch_modality(batch, supported_modalities=["text"]) == "text"

    def test_video_url_in_text_batch_becomes_message_when_supported(self):
        """A batch of texts with one video URL should become 'message' if video is supported."""
        batch = ["hello world", "https://youtu.be/dQw4w9WgXcQ", "another text"]
        assert infer_batch_modality(batch, supported_modalities=["text", "video"]) == "message"


class TestModalityToProcessorArg:
    def test_contains_expected_modalities(self):
        assert set(MODALITY_TO_PROCESSOR_ARG.keys()) == {"text", "image", "audio", "video", "message"}

    def test_maps_to_processor_arg_names(self):
        assert MODALITY_TO_PROCESSOR_ARG["image"] == "images"
        assert MODALITY_TO_PROCESSOR_ARG["video"] == "videos"
        assert MODALITY_TO_PROCESSOR_ARG["text"] == "text"
        assert MODALITY_TO_PROCESSOR_ARG["audio"] == "audio"
        assert MODALITY_TO_PROCESSOR_ARG["message"] == "message"


class TestInferModalityPilUnavailable:
    def test_pil_unavailable_text_still_works(self, monkeypatch):
        monkeypatch.setattr("sentence_transformers.base.modality.PILImage", None)
        assert infer_modality("hello world") == "text"

    def test_pil_unavailable_image_url_still_works(self, monkeypatch):
        monkeypatch.setattr("sentence_transformers.base.modality.PILImage", None)
        assert infer_modality("https://example.com/photo.jpg") == "image"


class TestInputFormatterInit:
    def test_explicit_structured(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        assert fmt.message_format == "structured"

    def test_explicit_flat(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        assert fmt.message_format == "flat"

    def test_auto_without_processor_defaults_to_structured(self):
        fmt = InputFormatter(model_type="test", message_format="auto")
        assert fmt.message_format == "structured"

    def test_auto_with_processor_infers_format(self):
        class FakeProcessor:
            chat_template = "Hello {{ message.content }}"

        fmt = InputFormatter(model_type="test", message_format="auto", processor=FakeProcessor())
        assert fmt.message_format == "flat"


class TestInferFormat:
    @pytest.mark.parametrize("model_type", ["apertus", "minicpm3"])
    def test_known_model_type(self, model_type):
        fmt = InputFormatter(model_type=model_type, message_format="structured")
        assert fmt._infer_format(None) == "flat"

    def test_structured_template_with_type_pattern(self):
        class FakeProcessor:
            chat_template = "{% for item in message.content %}{{ item.type }}{% endfor %}"

        fmt = InputFormatter(model_type="unknown", message_format="structured")
        assert fmt._infer_format(FakeProcessor()) == "structured"

    def test_flat_template_without_structured_patterns(self):
        class FakeProcessor:
            chat_template = "{{ message.content }}"

        fmt = InputFormatter(model_type="unknown", message_format="structured")
        assert fmt._infer_format(FakeProcessor()) == "flat"

    def test_no_chat_template(self):
        class FakeProcessor:
            pass

        fmt = InputFormatter(model_type="unknown", message_format="structured")
        assert fmt._infer_format(FakeProcessor()) == "structured"

    def test_chat_template_non_string(self):
        class FakeProcessor:
            chat_template = {"default": "some template"}

        fmt = InputFormatter(model_type="unknown", message_format="structured")
        assert fmt._infer_format(FakeProcessor()) == "structured"


class TestToMessage:
    def test_flat_single_text(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        result = fmt.to_message({"text": "hello"})
        assert result == [{"role": "user", "content": "hello"}]

    def test_flat_multimodal_falls_back_to_structured(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        result = fmt.to_message({"text": "hello", "image": "cat.jpg"})
        # Falls back to structured when multiple modalities
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert isinstance(result[0]["content"], list)

    def test_structured_single_modality(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        result = fmt.to_message({"text": "hello"})
        assert result == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]

    def test_structured_multimodal(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        result = fmt.to_message({"text": "a cat", "image": "cat.jpg"})
        assert len(result) == 1
        content = result[0]["content"]
        assert len(content) == 2
        types = {item["type"] for item in content}
        assert types == {"text", "image"}

    def test_structured_multimodal_preserves_dict_ordering(self):
        """Content items should follow the input dict's key order, not alphabetical."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        # "text" before "image" in the dict
        result = fmt.to_message({"text": "a cat", "image": "cat.jpg"})
        content = result[0]["content"]
        assert [item["type"] for item in content] == ["text", "image"]

        # Reversed: "image" before "text"
        result = fmt.to_message({"image": "cat.jpg", "text": "a cat"})
        content = result[0]["content"]
        assert [item["type"] for item in content] == ["image", "text"]

    def test_custom_role(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        result = fmt.to_message({"text": "hello"}, role="system")
        assert result == [{"role": "system", "content": "hello"}]


class TestNormalizeMessages:
    def test_flat_to_structured(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        messages = [{"role": "user", "content": "hello"}]
        result = fmt.normalize_messages(messages)
        assert result == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]

    def test_structured_to_flat_single_text(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        result = fmt.normalize_messages(messages)
        assert result == [{"role": "user", "content": "hello"}]

    def test_structured_to_flat_multi_item_keeps_structured(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "image": "cat.jpg"},
                ],
            }
        ]
        result = fmt.normalize_messages(messages)
        # Can't flatten multi-item, keeps original
        assert result == messages

    def test_already_in_target_format(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [{"role": "user", "content": "hello"}]
        result = fmt.normalize_messages(messages)
        assert result == messages

    def test_invalid_message_skipped(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        messages = [{"invalid": "message"}, {"role": "user", "content": "hello"}]
        result = fmt.normalize_messages(messages)
        assert len(result) == 1
        assert result[0]["role"] == "user"

    def test_non_string_flat_content_kept_as_is(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        messages = [{"role": "user", "content": img}]
        result = fmt.normalize_messages(messages)
        assert result == messages


class TestParseInputs:
    def setup_method(self):
        self.fmt = InputFormatter(model_type="test", message_format="structured")

    def test_text_inputs(self):
        modality, inputs, extra = self.fmt.parse_inputs(["hello", "world"])
        assert modality == "text"
        assert inputs == {"text": ["hello", "world"]}
        assert dict(extra) == {}

    def test_text_pair_inputs(self):
        modality, inputs, extra = self.fmt.parse_inputs([("q1", "d1"), ("q2", "d2")])
        assert modality == "text"
        assert inputs == {"text": [("q1", "d1"), ("q2", "d2")]}

    def test_image_url_inputs(self):
        urls = ["https://example.com/a.jpg", "https://example.com/b.png"]
        modality, inputs, extra = self.fmt.parse_inputs(urls)
        assert modality == "image"
        assert inputs == {"image": urls}

    def test_audio_ndarray_inputs(self):
        samples = [np.zeros(16000), np.zeros(16000)]
        modality, inputs, extra = self.fmt.parse_inputs(samples)
        assert modality == "audio"
        assert inputs["audio"] is not None
        assert len(inputs["audio"]) == 2

    def test_video_ndarray_inputs(self):
        samples = [np.zeros((8, 3, 224, 224)), np.zeros((8, 3, 224, 224))]
        modality, inputs, extra = self.fmt.parse_inputs(samples)
        assert modality == "video"
        assert len(inputs["video"]) == 2

    def test_audio_dict_unwraps_array_and_collects_sampling_rate(self):
        audio_dicts = [
            {"array": np.zeros(16000), "sampling_rate": 16000},
            {"array": np.zeros(16000), "sampling_rate": 16000},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(audio_dicts)
        assert modality == "audio"
        assert len(inputs["audio"]) == 2
        assert extra["audio"]["sampling_rate"] == 16000

    def test_video_dict_unwraps_array_and_collects_metadata(self):
        video_dicts = [
            {"array": np.zeros((8, 3, 224, 224)), "video_metadata": {"fps": 30}},
            {"array": np.zeros((8, 3, 224, 224)), "video_metadata": {"fps": 24}},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(video_dicts)
        assert modality == "video"
        assert len(inputs["video"]) == 2
        assert extra["video"]["video_metadata"] == [{"fps": 30}, {"fps": 24}]

    def test_video_metadata_stays_aligned_when_mixing_wrapped_and_raw(self):
        """A raw video before a dict-wrapped one must not shift the metadata onto the wrong video.

        https://github.com/huggingface/sentence-transformers/issues/3874
        """
        raw = np.zeros((4, 3, 8, 8))
        wrapped = {"array": np.ones((6, 3, 8, 8)), "video_metadata": {"fps": 15, "total_num_frames": 6}}
        modality, inputs, extra = self.fmt.parse_inputs([raw, wrapped])
        assert modality == "video"
        assert len(inputs["video"]) == 2
        metadata = extra["video"]["video_metadata"]
        assert len(metadata) == 2
        # The raw video gets inferred defaults, mirroring what transformers builds without metadata
        assert metadata[0]["total_num_frames"] == 4
        assert metadata[0]["fps"] is None
        assert metadata[0]["frames_indices"] == [0, 1, 2, 3]
        # The explicit metadata stays with the video it was attached to
        assert metadata[1] == {"fps": 15, "total_num_frames": 6}

    @pytest.mark.parametrize("wrapped_frames", [False, True])
    def test_video_metadata_filled_for_frame_list_video(self, wrapped_frames):
        frames = [np.zeros((3, 8, 8)) for _ in range(4)]
        wrapped = {"array": np.ones((6, 3, 8, 8)), "video_metadata": {"fps": 15, "total_num_frames": 6}}
        sample = {"array": frames, "video_metadata": None} if wrapped_frames else {"video": frames}
        modality, inputs, extra = self.fmt.parse_inputs([sample, wrapped])
        assert modality == "video"
        metadata = extra["video"]["video_metadata"]
        assert metadata[0]["total_num_frames"] == 4
        assert metadata[0]["frames_indices"] == [0, 1, 2, 3]
        assert metadata[1] == {"fps": 15, "total_num_frames": 6}

    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("frame_type", ["pil", "numpy", "torch"])
    @pytest.mark.parametrize("wrapped_frames", [False, True])
    def test_frames_stay_one_video_in_processor(self, container, frame_type, wrapped_frames):
        frames = [Image.new("RGB", (4, 4)) for _ in range(2)]
        if frame_type == "numpy":
            frames = [np.array(frame) for frame in frames]
        elif frame_type == "torch":
            frames = [torch.from_numpy(np.array(frame)) for frame in frames]
        sample = (
            {"array": container(frames), "video_metadata": None} if wrapped_frames else {"video": container(frames)}
        )
        _, inputs, _ = self.fmt.parse_inputs([sample])
        videos = make_batched_videos(inputs["video"])
        assert len(videos) == 1
        assert videos[0].shape == (2, 4, 4, 3)

    def test_video_metadata_key_dropped_when_no_sample_carries_it(self):
        samples = [np.zeros((8, 3, 224, 224)), np.zeros((8, 3, 224, 224))]
        modality, inputs, extra = self.fmt.parse_inputs(samples)
        assert modality == "video"
        assert dict(extra) == {}

    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("wrapped_frames", [False, True])
    def test_video_collection_metadata_matches_each_content_item(self, container, wrapped_frames):
        raw = np.zeros((2, 3, 8, 8))
        frames = [np.zeros((3, 8, 8)) for _ in range(3)]
        metadata = {"fps": 15, "total_num_frames": 4}
        wrapped = {"array": np.zeros((4, 3, 8, 8)), "video_metadata": metadata}
        frame_video = {"array": frames, "video_metadata": None} if wrapped_frames else frames
        samples = [
            {"video": container([raw, frame_video])},
            wrapped,
        ]
        modality, inputs, extra = self.fmt.parse_inputs(samples)
        _, result = self.fmt.batch_to_message(modality, inputs)
        videos = [item["video"] for messages in result["message"] for item in messages[0]["content"]]
        entries = extra["video"]["video_metadata"]
        assert len(videos) == len(entries) == 3
        assert [len(video) for video in videos] == [2, 3, 4]
        assert [entry["total_num_frames"] for entry in entries] == [2, 3, 4]
        assert entries[1]["frames_indices"] == [0, 1, 2]
        assert entries[2] is metadata
        assert samples[0]["video"][1] is frame_video

    @pytest.mark.parametrize("container", [list, tuple])
    def test_audio_collection_unwraps_each_recording(self, container):
        arrays = [np.zeros(8), np.zeros(16)]
        samples = [{"audio": container({"array": array, "sampling_rate": 16000} for array in arrays)}]
        modality, inputs, extra = self.fmt.parse_inputs(samples)
        _, result = self.fmt.batch_to_message(modality, inputs)
        content = result["message"][0][0]["content"]
        assert [item["audio"] for item in content] == arrays
        assert extra["audio"]["sampling_rate"] == 16000
        samples[0]["audio"][1]["sampling_rate"] = 8000
        with pytest.raises(ValueError, match="sampling rates"):
            self.fmt.parse_inputs(samples)

    def test_video_metadata_with_metadata_less_path_raises(self):
        wrapped = {"array": np.ones((4, 3, 8, 8)), "video_metadata": {"fps": 15, "total_num_frames": 4}}
        with pytest.raises(ValueError, match="every video"):
            self.fmt.parse_inputs(["https://example.com/a.mp4", wrapped])

    def test_conflicting_sampling_rates_raise(self):
        """https://github.com/huggingface/sentence-transformers/issues/3874"""
        audio_dicts = [
            {"array": np.zeros(1600), "sampling_rate": 16000},
            {"array": np.zeros(4410), "sampling_rate": 44100},
        ]
        with pytest.raises(ValueError, match="sampling rates"):
            self.fmt.parse_inputs(audio_dicts)

    def test_matching_sampling_rates_do_not_raise(self):
        audio_dicts = [
            {"array": np.zeros(1600), "sampling_rate": 16000},
            {"array": np.zeros(3200), "sampling_rate": 16000},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(audio_dicts)
        assert modality == "audio"
        assert extra["audio"]["sampling_rate"] == 16000

    def test_message_dict_inputs(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "user", "content": "world"},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(messages)
        assert modality == "message"
        # Single message dicts get wrapped in lists
        assert inputs["message"] == [[messages[0]], [messages[1]]]

    def test_multimodal_dict_inputs(self):
        dicts = [
            {"image": "cat.jpg", "text": "a cat"},
            {"image": "dog.jpg", "text": "a dog"},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(dicts)
        assert modality == ("image", "text")
        assert inputs["image"] == ["cat.jpg", "dog.jpg"]
        assert inputs["text"] == ["a cat", "a dog"]

    def test_multimodal_dict_inputs_preserves_key_ordering(self):
        """Output dict key order should match the input dicts' key order, not the modality tuple."""
        # Input dicts have "text" before "image"
        dicts = [
            {"text": "a cat", "image": "cat.jpg"},
            {"text": "a dog", "image": "dog.jpg"},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(dicts)
        # Modality tuple is sorted alphabetically by infer_modality
        assert modality == ("image", "text")
        # But the output dict keys should preserve the input ordering: text first
        assert list(inputs.keys()) == ["text", "image"]

        # Reversed input ordering: "image" before "text"
        dicts = [
            {"image": "cat.jpg", "text": "a cat"},
            {"image": "dog.jpg", "text": "a dog"},
        ]
        modality, inputs, extra = self.fmt.parse_inputs(dicts)
        assert list(inputs.keys()) == ["image", "text"]

    @pytest.mark.parametrize("supported_modalities", [None, ["message"], [("image", "text"), "message"]])
    @pytest.mark.parametrize("collections", [False, True])
    def test_multimodal_batch_preserves_each_samples_key_order(self, supported_modalities, collections):
        fmt = InputFormatter(model_type="test", message_format="structured", supported_modalities=supported_modalities)
        texts = ["text_a", "text_b"] if collections else "text_a"
        images = ["image_a", "image_b"] if collections else "image_a"
        samples = [{"text": texts, "image": images}, {"image": images, "text": texts}]
        modality, inputs, _ = fmt.parse_inputs(samples)
        assert modality == "message"
        text_content = [{"type": "text", "text": text} for text in (texts if collections else [texts])]
        image_content = [{"type": "image", "image": image} for image in (images if collections else [images])]
        assert inputs["message"] == [
            [{"role": "user", "content": text_content + image_content}],
            [{"role": "user", "content": image_content + text_content}],
        ]
        assert [list(sample) for sample in samples] == [["text", "image"], ["image", "text"]]

    def test_different_key_orders_keep_native_processor_arguments(self):
        fmt = InputFormatter(model_type="test", supported_modalities=[("image", "text")])
        modality, inputs, _ = fmt.parse_inputs(
            [
                {"text": "a cat", "image": "cat.jpg"},
                {"image": "dog.jpg", "text": "a dog"},
            ]
        )
        assert modality == ("image", "text")
        assert inputs == {"text": ["a cat", "a dog"], "image": ["cat.jpg", "dog.jpg"]}

    def test_multimodal_dict_audio_only_wrapper_raw_array(self):
        """A ``{"audio": array}`` wrapper with a raw array should behave like bare audio inputs."""
        arr = np.zeros(16000)
        modality, inputs, extra = self.fmt.parse_inputs([{"audio": arr}])
        assert modality == "audio"
        assert len(inputs["audio"]) == 1
        assert inputs["audio"][0] is arr
        assert dict(extra) == {}

    def test_single_key_image_dict_unwraps(self):
        """A ``{"image": pil}`` wrapper should behave like a bare PIL image input."""
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        modality, inputs, extra = self.fmt.parse_inputs([{"image": img}])
        assert modality == "image"
        assert len(inputs["image"]) == 1
        assert inputs["image"][0] is img
        assert dict(extra) == {}

    def test_single_key_text_dict_unwraps(self):
        """A ``{"text": "hello"}`` wrapper should behave like a bare text input."""
        modality, inputs, extra = self.fmt.parse_inputs([{"text": "hello"}])
        assert modality == "text"
        assert inputs == {"text": ["hello"]}
        assert dict(extra) == {}

    def test_multimodal_dict_unwraps_nested_audio_dict(self):
        """A ``{"audio": {"array": ..., "sampling_rate": ...}}`` wrapper should unwrap the nested dict."""
        arr = np.zeros(16000)
        modality, inputs, extra = self.fmt.parse_inputs([{"audio": {"array": arr, "sampling_rate": 16000}}])
        assert modality == "audio"
        assert len(inputs["audio"]) == 1
        assert inputs["audio"][0] is arr
        assert extra["audio"]["sampling_rate"] == 16000

    def test_multimodal_dict_unwraps_nested_video_dict(self):
        """A ``{"video": {"array": ..., "video_metadata": ...}}`` wrapper should unwrap the nested dict."""
        arr = np.zeros((8, 3, 224, 224))
        modality, inputs, extra = self.fmt.parse_inputs([{"video": {"array": arr, "video_metadata": {"fps": 30}}}])
        assert modality == "video"
        assert len(inputs["video"]) == 1
        assert inputs["video"][0] is arr
        assert extra["video"]["video_metadata"] == [{"fps": 30}]

    def test_multimodal_dict_unwraps_audio_alongside_text(self):
        """Audio should unwrap even when combined with other modalities in the same dict."""
        arr = np.zeros(16000)
        modality, inputs, extra = self.fmt.parse_inputs(
            [{"audio": {"array": arr, "sampling_rate": 16000}, "text": "describe this"}]
        )
        assert modality == ("audio", "text")
        assert inputs["audio"][0] is arr
        assert inputs["text"] == ["describe this"]
        assert extra["audio"]["sampling_rate"] == 16000

    def test_multimodal_dict_unwraps_video_alongside_text(self):
        """Video metadata should survive alongside other modalities, as the #3864 error message advises."""
        arr = np.zeros((8, 3, 224, 224))
        modality, inputs, extra = self.fmt.parse_inputs(
            [{"video": {"array": arr, "video_metadata": {"fps": 30}}, "text": "describe this"}]
        )
        assert modality == ("text", "video")
        assert inputs["video"][0] is arr
        assert inputs["text"] == ["describe this"]
        assert extra["video"]["video_metadata"] == [{"fps": 30}]

    def test_multimodal_dict_unwraps_audio_decoder(self):
        """A ``{"audio": AudioDecoder}`` wrapper should unwrap the decoder into a raw array."""
        pytest.importorskip("torchcodec")
        import io
        import wave

        from torchcodec.decoders import AudioDecoder

        sample_rate = 16000
        pcm = np.zeros(sample_rate, dtype=np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sample_rate)
            f.writeframes(pcm.tobytes())
        decoder = AudioDecoder(torch.frombuffer(buf.getvalue(), dtype=torch.uint8))

        modality, inputs, extra = self.fmt.parse_inputs([{"audio": decoder}])
        assert modality == "audio"
        assert isinstance(inputs["audio"][0], np.ndarray)
        assert extra["audio"]["sampling_rate"] == sample_rate

    def test_multimodal_dict_unwraps_video_decoder(self):
        """A ``{"video": VideoDecoder}`` wrapper should unwrap the decoder and collect metadata."""
        pytest.importorskip("torchcodec")
        av = pytest.importorskip("av")
        import io

        from torchcodec.decoders import VideoDecoder

        num_frames, fps, height, width = 4, 30, 32, 32
        buf = io.BytesIO()
        try:
            with av.open(buf, mode="w", format="mp4") as container:
                stream = container.add_stream("h264", rate=fps)
                stream.width = width
                stream.height = height
                stream.pix_fmt = "yuv420p"
                for _ in range(num_frames):
                    frame = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), dtype=np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
        except Exception as exc:
            pytest.skip(f"H.264 encoding support is unavailable in this PyAV/FFmpeg build: {exc}")
        decoder = VideoDecoder(torch.frombuffer(buf.getvalue(), dtype=torch.uint8))

        modality, inputs, extra = self.fmt.parse_inputs([{"video": decoder}])
        assert modality == "video"
        assert inputs["video"][0].shape[0] == num_frames
        assert extra["video"]["video_metadata"][0]["total_num_frames"] == num_frames

    def test_mixed_modalities_batch_to_message(self):
        PIL = pytest.importorskip("PIL.Image")
        img = PIL.new("RGB", (10, 10))
        mixed = ["some text", img]
        modality, inputs, extra = self.fmt.parse_inputs(mixed)
        assert modality == "message"
        assert "message" in inputs
        assert len(inputs["message"]) == 2

    @pytest.mark.parametrize(
        "message_format, chat",
        [
            ("flat", [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]),
            ("structured", [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]),
        ],
    )
    def test_mixed_batch_preserves_chat_and_pair_roles(self, message_format, chat):
        fmt = InputFormatter(model_type="test", message_format=message_format)
        pair = ("query", "document")

        modality, inputs, _ = fmt.parse_inputs([{"text": pair}, chat])

        assert modality == "message"
        assert inputs["message"] == [fmt.pair_to_messages(pair), chat]

    def test_mixed_single_and_multimodal_dict(self):
        """Image + text+image dict should produce valid structured messages for both."""
        inputs = [
            "https://example.com/cat.jpg",  # image URL
            {"image": "https://example.com/dog.jpg", "text": "a dog"},  # multimodal dict
        ]
        modality, result, extra = self.fmt.parse_inputs(inputs)
        assert modality == "message"
        assert len(result["message"]) == 2

        # First: image-only message
        img_msg = result["message"][0]
        assert len(img_msg) == 1
        assert img_msg[0]["content"] == [{"type": "image", "image": "https://example.com/cat.jpg"}]

        # Second: multimodal message with both image and text content entries
        multi_msg = result["message"][1]
        assert len(multi_msg) == 1
        content = multi_msg[0]["content"]
        assert len(content) == 2
        content_types = {item["type"] for item in content}
        assert content_types == {"image", "text"}

    def test_returns_modality_keyed_dict_not_processor_arg_keyed(self):
        """Verify parse_inputs uses modality names as keys, not processor arg names."""
        PIL = pytest.importorskip("PIL.Image")
        imgs = [PIL.new("RGB", (10, 10)), PIL.new("RGB", (10, 10))]
        modality, inputs, extra = self.fmt.parse_inputs(imgs)
        assert modality == "image"
        # Key should be "image", not "images"
        assert "image" in inputs
        assert "images" not in inputs

    def test_image_url_classified_as_text_when_unsupported(self):
        """parse_inputs should respect supported_modalities from InputFormatter."""
        fmt = InputFormatter(model_type="test", message_format="structured", supported_modalities=["text"])
        image_url = "https://example.com/photo.jpg"
        modality, inputs, extra = fmt.parse_inputs(["hello", image_url, "world"])
        assert modality == "text"
        assert inputs == {"text": ["hello", image_url, "world"]}


class TestBatchToMessage:
    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("frame_type", ["pil", "numpy", "torch", "path", "url"])
    @pytest.mark.parametrize("paired", [False, True])
    def test_video_frames_stay_one_content_item(self, container, frame_type, paired, tmp_path):
        fmt = InputFormatter(model_type="test", message_format="structured")
        paths = [str(tmp_path / "frame_a.png"), str(tmp_path / "frame_b.jpg")]
        if frame_type == "path":
            for path in paths:
                Image.new("RGB", (4, 4)).save(path)
        frames = {
            "pil": [Image.new("RGB", (4, 4)) for _ in range(2)],
            "numpy": [np.zeros((4, 4, 3)) for _ in range(2)],
            "torch": [torch.zeros((3, 4, 4)) for _ in range(2)],
            "path": paths,
            "url": ["https://example.com/frame_a.png", "https://example.com/frame_b.jpg"],
        }[frame_type]
        value = container(frames)
        sample = {"text": "Describe this clip", "video": value}
        modality, inputs, extra = fmt.parse_inputs([("query", sample)] if paired else [sample])
        if modality != "message":
            _, inputs = fmt.batch_to_message(modality, inputs)
        messages = inputs["message"][0]
        assert len(messages) == (2 if paired else 1)
        content = messages[-1]["content"]
        assert [item["type"] for item in content] == ["text", "video"]
        assert isinstance(content[1]["video"], list)
        assert len(content[1]["video"]) == len(frames)
        assert all(actual is expected for actual, expected in zip(content[1]["video"], frames))
        assert sample["video"] is value
        assert not extra

    @pytest.mark.parametrize("container", [list, tuple])
    def test_video_frame_detection_checks_every_item(self, container):
        fmt = InputFormatter(model_type="test", message_format="structured")
        frame = np.zeros((3, 4, 4))
        video = np.zeros((2, 3, 4, 4))
        modality, inputs, _ = fmt.parse_inputs([{"video": container([frame, video])}])
        _, inputs = fmt.batch_to_message(modality, inputs)
        content = inputs["message"][0][0]["content"]
        assert len(content) == 2
        assert content[0]["video"] is frame
        assert content[1]["video"] is video

    def test_ambiguous_frame_urls_can_be_wrapped(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        paths = ["https://example.com/frame/1", "https://example.com/frame/2"]
        samples = [{"video": paths}, {"video": {"array": paths}}]
        modality, inputs, _ = fmt.parse_inputs(samples)
        _, inputs = fmt.batch_to_message(modality, inputs)
        contents = [messages[0]["content"] for messages in inputs["message"]]
        assert contents[0] == [{"type": "video", "video": path} for path in paths]
        assert contents[1] == [{"type": "video", "video": paths}]

    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("text_count", [2, 4])
    @pytest.mark.parametrize("images_first", [False, True])
    @pytest.mark.parametrize("paired", [False, True])
    def test_text_and_image_collections_preserve_content_order(self, container, text_count, images_first, paired):
        fmt = InputFormatter(model_type="test", message_format="structured")
        texts = container(f"text {index}" for index in range(text_count))
        images = container(Image.new("RGB", (2, 2)) for _ in range(2))
        sample = {"image": images, "text": texts} if images_first else {"text": texts, "image": images}
        modality, inputs, _ = fmt.parse_inputs([("query", sample)] if paired else [sample])
        if modality != "message":
            _, inputs = fmt.batch_to_message(modality, inputs)

        text_content = [{"type": "text", "text": text} for text in texts]
        image_content = [{"type": "image", "image": image} for image in images]
        expected = image_content + text_content if images_first else text_content + image_content
        assert len(inputs["message"]) == 1
        messages = inputs["message"][0]
        assert [message["role"] for message in messages] == (["query", "document"] if paired else ["user"])
        assert messages[-1]["content"] == expected

    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("frame_container", [list, tuple])
    @pytest.mark.parametrize("wrapped_frames,paired", [(False, False), (True, False), (False, True)])
    def test_multiple_videos_and_frame_list_preserve_sample_boundaries(
        self, container, frame_container, wrapped_frames, paired
    ):
        fmt = InputFormatter(model_type="test", message_format="structured")
        frames_a = frame_container(Image.new("RGB", (2, 2)) for _ in range(2))
        frames_b = frame_container(Image.new("RGB", (2, 2)) for _ in range(3))
        video_a = {"array": frames_a, "video_metadata": None} if wrapped_frames else frames_a
        video_b = {"array": frames_b, "video_metadata": None} if wrapped_frames else frames_b
        samples = [
            {"text": "two videos", "video": container([video_a, video_b])},
            {"text": "one video", "video": video_a},
        ]
        detected, result, _ = fmt.parse_inputs([("query", sample) for sample in samples] if paired else samples)
        if detected != "message":
            _, result = fmt.batch_to_message(detected, result)
        documents = [[messages[-1]] for messages in result["message"]]
        assert documents == [
            [
                {
                    "role": "document" if paired else "user",
                    "content": [
                        {"type": "text", "text": "two videos"},
                        {"type": "video", "video": list(frames_a)},
                        {"type": "video", "video": list(frames_b)},
                    ],
                }
            ],
            [
                {
                    "role": "document" if paired else "user",
                    "content": [
                        {"type": "text", "text": "one video"},
                        {"type": "video", "video": list(frames_a)},
                    ],
                }
            ],
        ]

    @pytest.mark.parametrize("container", [list, tuple])
    def test_explicit_text_pair_keeps_pair_roles(self, container):
        fmt = InputFormatter(model_type="test", message_format="structured")
        detected, inputs, _ = fmt.parse_inputs([{"text": container(["query", "document"])}])
        _, result = fmt.batch_to_message(detected, inputs)
        assert result["message"] == [
            [
                {"role": "query", "content": [{"type": "text", "text": "query"}]},
                {"role": "document", "content": [{"type": "text", "text": "document"}]},
            ]
        ]

    @pytest.mark.parametrize("modality", ["image", "audio", "video"])
    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("with_text", [False, True])
    def test_media_collection_preserves_sample_boundaries(self, modality, container, with_text):
        fmt = InputFormatter(model_type="test", message_format="structured")
        media = {
            "image": [Image.new("RGB", (2, 2)) for _ in range(3)],
            "audio": [np.zeros(8) for _ in range(3)],
            "video": [np.zeros((2, 3, 2, 2)) for _ in range(3)],
        }[modality]
        samples = [{modality: container(media[:2])}, {modality: container(media[2:])}]
        if with_text:
            samples = [{"text": "19 inch monitor", **sample} for sample in samples]

        detected, inputs, _ = fmt.parse_inputs(samples)
        _, result = fmt.batch_to_message(detected, inputs)

        assert len(result["message"]) == 2
        for messages, items in zip(result["message"], [media[:2], media[2:]], strict=True):
            expected = [{"type": modality, modality: item} for item in items]
            if with_text:
                expected.insert(0, {"type": "text", "text": "19 inch monitor"})
            assert messages == [{"role": "user", "content": expected}]
        assert list(samples[0]) == (["text", modality] if with_text else [modality])
        assert samples[0][modality][0] is media[0]
        assert len(samples[0][modality]) == 2

    def setup_method(self):
        self.fmt = InputFormatter(model_type="test", message_format="structured")

    def test_str_modality(self):
        processor_inputs = {"text": ["hello", "world"]}
        modality, result = self.fmt.batch_to_message("text", processor_inputs)
        assert modality == "message"
        assert "message" in result
        assert len(result["message"]) == 2

    def test_tuple_modality(self):
        processor_inputs = {"image": ["cat.jpg", "dog.jpg"], "text": ["a cat", "a dog"]}
        modality, result = self.fmt.batch_to_message(("image", "text"), processor_inputs)
        assert modality == "message"
        assert len(result["message"]) == 2
        # Each message should have been created from both modalities
        for msg_list in result["message"]:
            assert isinstance(msg_list, list)

    def test_tuple_modality_preserves_processor_inputs_ordering(self):
        """Content items should follow processor_inputs key order, not the modality tuple order."""
        # processor_inputs has "text" before "image", but modality tuple is alphabetical
        processor_inputs = {"text": ["a cat", "a dog"], "image": ["cat.jpg", "dog.jpg"]}
        modality, result = self.fmt.batch_to_message(("image", "text"), processor_inputs)
        for msg_list in result["message"]:
            content = msg_list[0]["content"]
            assert [item["type"] for item in content] == ["text", "image"]

        # Reversed: "image" before "text" in processor_inputs
        processor_inputs = {"image": ["cat.jpg", "dog.jpg"], "text": ["a cat", "a dog"]}
        modality, result = self.fmt.batch_to_message(("image", "text"), processor_inputs)
        for msg_list in result["message"]:
            content = msg_list[0]["content"]
            assert [item["type"] for item in content] == ["image", "text"]

    def test_roundtrip_parse_then_convert(self):
        """parse_inputs -> batch_to_message should work without key mapping issues."""
        mod, inputs, extra = self.fmt.parse_inputs(["hello", "world"])
        assert mod == "text"
        new_mod, new_inputs = self.fmt.batch_to_message(mod, inputs)
        assert new_mod == "message"
        assert len(new_inputs["message"]) == 2

    def test_two_element_video_not_routed_to_pair(self, tmp_path):
        """A 2-frame video (2 image paths) stays one video message, not a query/document pair (#3840)."""
        frames = [str(tmp_path / "frame1.png"), str(tmp_path / "frame2.png")]
        for frame in frames:
            Image.new("RGB", (4, 4)).save(frame)
        modality, processor_inputs, _ = self.fmt.parse_inputs([{"video": frames}])
        modality, result = self.fmt.batch_to_message(modality, processor_inputs)
        assert modality == "message"
        messages = result["message"][0]
        # A single "user" message, not a ("query", "document") pair
        assert [msg["role"] for msg in messages] == ["user"]
        assert messages[0]["content"] == [{"type": "video", "video": frames}]

    def test_two_element_text_still_routed_to_pair(self):
        """A 2-element text input keeps routing to query/document roles (#3840)."""
        processor_inputs = {"text": [["a query", "a document"]]}
        modality, result = self.fmt.batch_to_message("text", processor_inputs)
        assert modality == "message"
        messages = result["message"][0]
        assert [msg["role"] for msg in messages] == ["query", "document"]


class TestPrependPromptToMessages:
    def test_structured_format(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        messages = [[{"role": "user", "content": [{"type": "text", "text": "hello"}]}]]
        result = fmt.prepend_prompt_to_messages(messages, "Search: ")
        assert len(result[0]) == 2
        system_msg = result[0][0]
        assert system_msg["role"] == "system"
        assert system_msg["content"] == [{"type": "text", "text": "Search: "}]

    def test_flat_format(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [[{"role": "user", "content": "hello"}]]
        result = fmt.prepend_prompt_to_messages(messages, "Search: ")
        assert len(result[0]) == 2
        system_msg = result[0][0]
        assert system_msg["role"] == "system"
        assert system_msg["content"] == "Search: "

    def test_multiple_message_lists(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [
            [{"role": "user", "content": "hello"}],
            [{"role": "user", "content": "world"}],
        ]
        result = fmt.prepend_prompt_to_messages(messages, "Query: ")
        assert len(result) == 2
        assert all(r[0]["role"] == "system" for r in result)


class TestPrependPromptToTexts:
    def setup_method(self):
        self.fmt = InputFormatter(model_type="test", message_format="structured")

    def test_single_texts(self):
        result = self.fmt.prepend_prompt_to_texts(["hello", "world"], "Search: ")
        assert result == ["Search: hello", "Search: world"]

    def test_text_pairs(self):
        result = self.fmt.prepend_prompt_to_texts([("query", "document")], "Search: ")
        assert result == [["Search: query", "document"]]

    def test_mixed_singles_and_pairs(self):
        result = self.fmt.prepend_prompt_to_texts(["hello", ["q", "d"]], "P: ")
        assert result == ["P: hello", ["P: q", "d"]]


class TestParseInputsEmpty:
    def test_empty_inputs_returns_empty_text(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        modality, inputs, extra = fmt.parse_inputs([])
        assert modality == "text"
        assert inputs == {"text": []}
        assert dict(extra) == {}


class TestNormalizeMessagesPreservesKeys:
    def test_extra_keys_preserved_flat_to_structured(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        messages = [{"role": "user", "content": "hello", "name": "Alice"}]
        result = fmt.normalize_messages(messages)
        assert result[0]["name"] == "Alice"
        assert result[0]["content"] == [{"type": "text", "text": "hello"}]

    def test_extra_keys_preserved_structured_to_flat(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}], "name": "Bob"}]
        result = fmt.normalize_messages(messages)
        assert result[0]["name"] == "Bob"
        assert result[0]["content"] == "hello"


class TestPrependPromptToMessagesNonShared:
    def test_system_messages_are_independent(self):
        """Each message list should get its own system message dict (no shared mutable state)."""
        fmt = InputFormatter(model_type="test", message_format="flat")
        messages = [
            [{"role": "user", "content": "hello"}],
            [{"role": "user", "content": "world"}],
        ]
        result = fmt.prepend_prompt_to_messages(messages, "Query: ")
        # Mutating one system message should not affect the other
        result[0][0]["extra"] = "mutated"
        assert "extra" not in result[1][0]


class TestInferFormatFlattened:
    def test_empty_chat_template_returns_structured(self):
        class EmptyTemplateProcessor:
            chat_template = ""

        fmt = InputFormatter(model_type="unknown", message_format="structured")
        assert fmt._infer_format(EmptyTemplateProcessor()) == "structured"


class TestIsNonTextPair:
    def test_text_pair_is_not_non_text(self):
        assert _is_non_text_pair(("hello", "world")) is False

    def test_text_pair_list_is_not_non_text(self):
        assert _is_non_text_pair(["hello", "world"]) is False

    def test_image_text_pair(self):
        img = Image.new("RGB", (32, 32))
        assert _is_non_text_pair((img, "some text")) is True

    def test_text_image_pair(self):
        img = Image.new("RGB", (32, 32))
        assert _is_non_text_pair(("some text", img)) is True

    def test_image_image_pair(self):
        img1 = Image.new("RGB", (32, 32))
        img2 = Image.new("RGB", (32, 32))
        assert _is_non_text_pair((img1, img2)) is True

    def test_array_text_pair(self):
        arr = np.random.randn(16000).astype(np.float32)
        assert _is_non_text_pair((arr, "some text")) is True

    def test_tensor_text_pair(self):
        tensor = torch.randn(16000)
        assert _is_non_text_pair((tensor, "some text")) is True

    def test_single_element_not_pair(self):
        assert _is_non_text_pair(("hello",)) is False

    def test_three_elements_not_pair(self):
        assert _is_non_text_pair(("a", "b", "c")) is False

    def test_string_not_pair(self):
        assert _is_non_text_pair("hello") is False

    def test_message_dict_not_pair(self):
        msg = {"role": "user", "content": "hello"}
        assert _is_non_text_pair((msg, msg)) is False

    def test_list_of_message_dicts_not_pair(self):
        msgs = [{"role": "user", "content": "hello"}]
        assert _is_non_text_pair((msgs, "text")) is False


class TestPairToMessages:
    @pytest.mark.parametrize("modalities", [("text", "image"), ("image", "text")])
    def test_compound_modality_preserves_user_order_in_both_roles(self, modalities):
        fmt = InputFormatter(model_type="test", message_format="structured")
        values = {"text": "description", "image": "image_a"}
        sample = {modality: values[modality] for modality in modalities}
        result = fmt.pair_to_messages((sample, sample))
        assert [message["role"] for message in result] == ["query", "document"]
        for message in result:
            assert message["content"] == [{"type": modality, modality: values[modality]} for modality in modalities]

    @pytest.mark.parametrize("modality", ["image", "audio", "video"])
    @pytest.mark.parametrize("container", [list, tuple])
    @pytest.mark.parametrize("with_text", [False, True])
    def test_media_collection_matches_single_input_content(self, modality, container, with_text):
        fmt = InputFormatter(model_type="test", message_format="structured")
        sample = {modality: container(["a", "b"])}
        if with_text:
            sample = {"text": "description", **sample}
        result = fmt.pair_to_messages(("query", sample))
        detected, inputs, _ = fmt.parse_inputs([sample])
        _, single = fmt.batch_to_message(detected, inputs)
        assert result[1] == {**single["message"][0][0], "role": "document"}
        assert [item["type"] for item in result[1]["content"]] == (
            ["text", modality, modality] if with_text else [modality, modality]
        )

    def test_structured_same_modality(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        img1 = Image.new("RGB", (32, 32))
        img2 = Image.new("RGB", (32, 32))
        result = fmt.pair_to_messages((img1, img2))
        assert len(result) == 2
        assert result[0]["role"] == "query"
        assert result[1]["role"] == "document"
        assert result[0]["content"][0]["type"] == "image"
        assert result[1]["content"][0]["type"] == "image"

    def test_structured_cross_modality(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        img = Image.new("RGB", (32, 32))
        result = fmt.pair_to_messages((img, "some text"))
        assert len(result) == 2
        assert result[0]["role"] == "query"
        assert result[0]["content"][0]["type"] == "image"
        assert result[1]["role"] == "document"
        assert result[1]["content"][0]["type"] == "text"
        assert result[1]["content"][0]["text"] == "some text"

    def test_flat_format(self):
        fmt = InputFormatter(model_type="test", message_format="flat")
        img = Image.new("RGB", (32, 32))
        result = fmt.pair_to_messages((img, "some text"))
        assert len(result) == 2
        assert result[0]["role"] == "query"
        assert result[0]["content"] is img
        assert result[1]["role"] == "document"
        assert result[1]["content"] == "some text"

    def test_text_text_pair(self):
        fmt = InputFormatter(model_type="test", message_format="structured")
        result = fmt.pair_to_messages(("query text", "document text"))
        assert len(result) == 2
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][0]["text"] == "query text"
        assert result[1]["content"][0]["type"] == "text"
        assert result[1]["content"][0]["text"] == "document text"

    def test_compound_modality_expanded(self):
        """A dict with multiple modalities (e.g. text+image) should be expanded into
        separate content items, not wrapped as a single compound-typed item."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        doc = {"image": "https://example.com/photo.jpg", "text": "a photo"}
        result = fmt.pair_to_messages(("query text", doc))
        assert len(result) == 2
        assert result[0]["role"] == "query"
        assert result[1]["role"] == "document"

        # Document should have two separate content items, not one compound item
        doc_content = result[1]["content"]
        assert len(doc_content) == 2
        content_types = {item["type"] for item in doc_content}
        assert content_types == {"image", "text"}
        # Each item should have its modality as the key (not a tuple key)
        for item in doc_content:
            assert isinstance(item["type"], str)

    def test_single_key_dict_in_pair_unwraps(self):
        """A ``{"image": pil}`` wrapper inside a pair should unwrap to the bare PIL value."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        img = Image.new("RGB", (32, 32))
        result = fmt.pair_to_messages(("a query", {"image": img}))
        assert len(result) == 2
        assert result[1]["role"] == "document"
        # The content should reference the unwrapped image, not the wrapping dict
        assert result[1]["content"] == [{"type": "image", "image": img}]

    def test_media_urls_respect_supported_modalities(self):
        fmt = InputFormatter(model_type="test", supported_modalities=["text", "image", "message"])
        image_url = "https://example.com/photo.jpg"
        video_url = "https://example.com/clip.mp4"

        query, document = fmt.pair_to_messages((image_url, video_url))
        assert query["content"] == [{"type": "image", "image": image_url}]
        assert document["content"] == [{"type": "text", "text": video_url}]


class TestParseInputsPairs:
    def test_text_pairs_stay_as_text(self):
        """Text pairs should be detected as 'text' modality (tokenizer handles natively)."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        modality, inputs, _ = fmt.parse_inputs([("hello", "world"), ("foo", "bar")])
        assert modality == "text"
        assert "text" in inputs
        assert len(inputs["text"]) == 2

    def test_non_text_pairs_become_message(self):
        """Non-text pairs should be converted to message format."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        img1 = Image.new("RGB", (32, 32))
        img2 = Image.new("RGB", (32, 32))
        modality, inputs, _ = fmt.parse_inputs([(img1, "text1"), (img2, "text2")])
        assert modality == "message"
        assert "message" in inputs
        assert len(inputs["message"]) == 2
        # Each message should have query and document roles
        for messages in inputs["message"]:
            assert len(messages) == 2
            assert messages[0]["role"] == "query"
            assert messages[1]["role"] == "document"

    def test_image_image_pairs(self):
        """Image-image pairs should be converted to message format."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        img1 = Image.new("RGB", (32, 32))
        img2 = Image.new("RGB", (64, 64))
        modality, inputs, _ = fmt.parse_inputs([(img1, img2)])
        assert modality == "message"
        assert "message" in inputs
        messages = inputs["message"][0]
        assert messages[0]["content"][0]["type"] == "image"
        assert messages[1]["content"][0]["type"] == "image"

    def test_array_text_pairs(self):
        """Audio array + text pairs should be converted to message format."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        arr = np.random.randn(16000).astype(np.float32)
        modality, inputs, _ = fmt.parse_inputs([(arr, "transcription")])
        assert modality == "message"
        messages = inputs["message"][0]
        assert messages[0]["content"][0]["type"] == "audio"
        assert messages[1]["content"][0]["type"] == "text"

    def test_mixed_text_and_non_text_pairs_all_get_query_document_roles(self):
        """When a batch mixes text pairs and non-text pairs, text pairs must also
        go through pair_to_messages so they get query/document roles, not user role."""
        fmt = InputFormatter(model_type="test", message_format="structured")
        img = Image.new("RGB", (32, 32))
        inputs = [
            ("query text", "document text"),  # text pair
            (img, "caption"),  # non-text pair
        ]
        modality, result, _ = fmt.parse_inputs(inputs)
        assert modality == "message"
        assert len(result["message"]) == 2

        # Text pair must have query/document roles (not a single "user" message)
        text_pair_msgs = result["message"][0]
        assert len(text_pair_msgs) == 2
        assert text_pair_msgs[0]["role"] == "query"
        assert text_pair_msgs[1]["role"] == "document"
        assert text_pair_msgs[0]["content"][0]["text"] == "query text"
        assert text_pair_msgs[1]["content"][0]["text"] == "document text"

        # Non-text pair should also have query/document roles
        img_pair_msgs = result["message"][1]
        assert len(img_pair_msgs) == 2
        assert img_pair_msgs[0]["role"] == "query"
        assert img_pair_msgs[1]["role"] == "document"


class TestIsTextOnlyMessages:
    def test_flat_text_only(self):
        """Flat format messages with string content are text-only."""
        batch = [[{"role": "user", "content": "hello"}]]
        assert InputFormatter.is_text_only_messages(batch) is True

    def test_structured_text_only(self):
        """Structured format messages with only text items are text-only."""
        batch = [[{"role": "user", "content": [{"type": "text", "text": "hello"}]}]]
        assert InputFormatter.is_text_only_messages(batch) is True

    def test_structured_text_implicit_type(self):
        """Structured items without an explicit 'type' key default to text."""
        batch = [[{"role": "user", "content": [{"text": "hello"}]}]]
        assert InputFormatter.is_text_only_messages(batch) is True

    def test_structured_with_image(self):
        """Messages containing an image item are not text-only."""
        batch = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "url": "https://example.com/img.jpg"},
                        {"type": "text", "text": "describe this"},
                    ],
                }
            ]
        ]
        assert InputFormatter.is_text_only_messages(batch) is False

    def test_structured_with_audio(self):
        """Messages containing an audio item are not text-only."""
        batch = [[{"role": "user", "content": [{"type": "audio", "url": "https://example.com/a.wav"}]}]]
        assert InputFormatter.is_text_only_messages(batch) is False

    def test_mixed_batch_one_multimodal(self):
        """A batch is not text-only if any sample contains non-text content."""
        batch = [
            [{"role": "user", "content": "pure text"}],
            [{"role": "user", "content": [{"type": "image", "url": "https://example.com/img.jpg"}]}],
        ]
        assert InputFormatter.is_text_only_messages(batch) is False

    def test_empty_batch(self):
        """An empty batch is trivially text-only."""
        assert InputFormatter.is_text_only_messages([]) is True

    def test_content_not_str_or_list(self):
        """Non-string, non-list content is treated as non-text."""
        batch = [[{"role": "user", "content": 42}]]
        assert InputFormatter.is_text_only_messages(batch) is False

    def test_multiple_text_messages(self):
        """Multi-turn text-only conversations are text-only."""
        batch = [
            [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "follow-up"},
            ]
        ]
        assert InputFormatter.is_text_only_messages(batch) is True


class FakeProcessor:
    """Minimal stand-in exposing the two attributes the chat-template probes touch."""

    def __init__(self, chat_template):
        self.chat_template = chat_template

    def apply_chat_template(self, messages, tokenize=False, chat_template=None, **kwargs):
        if isinstance(chat_template, str) and ("{%" in chat_template or "{{" in chat_template):
            template = chat_template
        else:
            template = self.chat_template
            if isinstance(template, dict):
                template = template[chat_template or "default"]

        def raise_exception(message):
            raise TemplateError(message)

        return Environment().from_string(template).render(messages=messages, raise_exception=raise_exception, **kwargs)


class TestPairRolesFailure:
    @pytest.mark.parametrize(
        ("template", "supported"),
        [
            # Reranker templates select on both roles, either via a filter or a branch
            (RERANKER_TEMPLATE, True),
            (
                "{% for m in messages %}{% if m.role == 'query' %}Q{{ m.content }}"
                "{% elif m.role == 'document' %}D{{ m.content }}{% endif %}{% endfor %}",
                True,
            ),
            # Never mentions the roles yet passes both through, as ChatML templates do
            ("{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}", True),
            # Addresses the pair positionally rather than by role name
            ("Q: {{ messages[0].content }}\nD: {{ messages[1].content }}", True),
            ("{% for m in messages %}{{ m.content }}\n{% endfor %}", True),
            # Mentions both roles, but only in a branch a pair never reaches
            (
                "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}"
                "{% elif m.role == 'query' or m.role == 'document' %}{% endif %}{% endfor %}",
                False,
            ),
            # Half a pair is no better than none, the other side is still dropped
            ("{% for m in messages %}{% if m.role == 'query' %}{{ m.content }}{% endif %}{% endfor %}", False),
            (GENERIC_INSTRUCT_TEMPLATE, False),
            # Anything unrenderable is treated as unable to carry a pair
            ("{% for m in messages %}{{ m.content }}", False),
            ("{{ nope.missing.attribute }}", False),
            (None, False),
        ],
    )
    def test_detection(self, template, supported):
        assert (InputFormatter("bert", processor=FakeProcessor(template)).pair_roles_failure() is None) is supported

    @pytest.mark.parametrize(
        "filter_expression",
        ["| upper", "| capitalize", "| truncate(10)", "| wordwrap(4)", "| replace('a', 'z')", "| trim", "[:8]"],
    )
    def test_transformed_content_still_counts_as_rendered(self, filter_expression):
        """A template may reshape what it renders, and the content still reaches the model."""
        template = "{% for m in messages %}{{ m.content " + filter_expression + " }}\n{% endfor %}"
        assert InputFormatter("bert", processor=FakeProcessor(template)).pair_roles_failure() is None

    def test_probe_covers_structured_message_format(self):
        """Structured-format processors probe through typed content items rather than plain strings."""
        pass_through = "{% for m in messages %}{{ m.content[0].text }}\n{% endfor %}"
        formatter = InputFormatter("bert", processor=FakeProcessor(pass_through))
        assert formatter.message_format == "structured"
        assert formatter.pair_roles_failure() is None

        user_only = "{% for m in messages %}{% if m.role == 'user' %}{{ m.content[0].text }}{% endif %}{% endfor %}"
        formatter = InputFormatter("bert", processor=FakeProcessor(user_only))
        assert formatter.message_format == "structured"
        assert formatter.pair_roles_failure() is not None

    def test_probe_uses_the_render_kwargs(self):
        """Kwargs can select a named template, so the probe must measure the one the render uses.

        Qwen3-VL-Reranker ships a ``reranker`` template next to a ``default`` that drops the pair
        roles, selected through its configured ``processing_kwargs``.
        """
        processor = FakeProcessor({"default": GENERIC_INSTRUCT_TEMPLATE, "reranker": RERANKER_TEMPLATE})
        formatter = InputFormatter("bert", processor=processor)
        assert formatter.pair_roles_failure() is not None
        assert formatter.pair_roles_failure({"chat_template": "reranker"}) is None
        # Verdicts for different kwargs must not serve each other from the cache
        assert formatter.pair_roles_failure() is not None

    def test_failure_names_the_half_that_is_dropped(self):
        query_only = "{% for m in messages %}{% if m.role == 'query' %}{{ m.content }}{% endif %}{% endfor %}"
        assert "'document' content" in InputFormatter("bert", processor=FakeProcessor(query_only)).pair_roles_failure()

        both = InputFormatter("bert", processor=FakeProcessor(GENERIC_INSTRUCT_TEMPLATE))
        assert "'query' and 'document' content" in both.pair_roles_failure()

    def test_probe_is_rendered_lazily(self):
        """A template assigned after construction must still be picked up."""
        processor = FakeProcessor(GENERIC_INSTRUCT_TEMPLATE)
        formatter = InputFormatter("bert", processor=processor)
        processor.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        assert formatter.pair_roles_failure() is None

    def test_probe_reruns_after_a_rejected_template_is_replaced(self):
        """Replacing a rejected template is the documented remedy, so a stale verdict must not pin it."""
        processor = FakeProcessor(GENERIC_INSTRUCT_TEMPLATE)
        formatter = InputFormatter("bert", processor=processor)
        assert formatter.pair_roles_failure() is not None

        processor.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        assert formatter.pair_roles_failure() is None

    def test_probe_reruns_after_a_named_template_is_edited_in_place(self):
        """Fixing one entry of a named-template dict edits it in place, and must not hit a stale verdict."""
        processor = FakeProcessor({"default": GENERIC_INSTRUCT_TEMPLATE})
        formatter = InputFormatter("bert", processor=processor)
        assert formatter.pair_roles_failure() is not None

        processor.chat_template["default"] = "{% for m in messages %}{{ m.content }}{% endfor %}"
        assert formatter.pair_roles_failure() is None

    def test_failure_distinguishes_an_empty_render_from_a_raise(self):
        dropped = InputFormatter("bert", processor=FakeProcessor(GENERIC_INSTRUCT_TEMPLATE))
        assert "does not reach the rendered prompt" in dropped.pair_roles_failure()

        raised = InputFormatter("bert", processor=FakeProcessor("{{ nope() }}"))
        assert "it raised" in raised.pair_roles_failure()

        assert InputFormatter("bert").pair_roles_failure() == "the model has no chat template"
        assert InputFormatter("bert", processor=FakeProcessor(RERANKER_TEMPLATE)).pair_roles_failure() is None


SYSTEM_AND_USER_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}<|system|>\n{{ message['content'] }}\n"
    "{% elif message['role'] == 'user' %}<|user|>\n{{ message['content'] }}\n{% endif %}"
    "{% endfor %}"
)
USER_AND_ASSISTANT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}<|user|>\n{{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}<|assistant|>\n{{ message['content'] }}\n{% endif %}"
    "{% endfor %}"
)
SYSTEM_REJECTING_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
    "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
)


class TestSystemPromptFailure:
    @pytest.mark.parametrize(
        ("template", "supported"),
        [
            (SYSTEM_AND_USER_TEMPLATE, True),
            # Never mentions the role yet passes it through, as ChatML templates do
            ("{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}", True),
            # Addresses messages positionally rather than by role name
            ("S: {{ messages[0].content }}\nU: {{ messages[1].content }}", True),
            ("{% for m in messages %}{{ m.content }}\n{% endfor %}", True),
            # Mentions the system role, but drops its content
            (
                "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}"
                "{% elif m.role == 'system' %}{% endif %}{% endfor %}",
                False,
            ),
            # GritLM-style template: handles user/assistant and silently ignores system
            (USER_AND_ASSISTANT_TEMPLATE, False),
            (GENERIC_INSTRUCT_TEMPLATE, False),
            # Gemma 2-style template: explicitly raises on a system message
            (SYSTEM_REJECTING_TEMPLATE, False),
            # Anything unrenderable is treated as unable to carry a system prompt
            ("{% for m in messages %}{{ m.content }}", False),
            ("{{ nope.missing.attribute }}", False),
            (None, False),
        ],
    )
    def test_detection(self, template, supported):
        assert (InputFormatter("bert", processor=FakeProcessor(template)).system_prompt_failure() is None) is supported

    @pytest.mark.parametrize(
        "filter_expression",
        ["| upper", "| capitalize", "| truncate(10)", "| wordwrap(4)", "| replace('a', 'z')", "| trim", "[:8]"],
    )
    def test_transformed_content_still_counts_as_rendered(self, filter_expression):
        """A template may reshape what it renders, and the system prompt still reaches the model."""
        template = "{% for m in messages %}{{ m.content " + filter_expression + " }}\n{% endfor %}"
        assert InputFormatter("bert", processor=FakeProcessor(template)).system_prompt_failure() is None

    def test_probe_covers_structured_message_format(self):
        """Structured-format processors probe through typed content items rather than plain strings."""
        pass_through = "{% for m in messages %}{{ m.content[0].text }}\n{% endfor %}"
        formatter = InputFormatter("bert", processor=FakeProcessor(pass_through))
        assert formatter.message_format == "structured"
        assert formatter.system_prompt_failure() is None

        user_only = "{% for m in messages %}{% if m.role == 'user' %}{{ m.content[0].text }}{% endif %}{% endfor %}"
        formatter = InputFormatter("bert", processor=FakeProcessor(user_only))
        assert formatter.message_format == "structured"
        assert formatter.system_prompt_failure() is not None

    def test_probe_uses_the_render_kwargs(self):
        """Kwargs can select a named template, so the probe must measure the selected one and isolate cache entries."""
        processor = FakeProcessor({"default": USER_AND_ASSISTANT_TEMPLATE, "with_system": SYSTEM_AND_USER_TEMPLATE})
        formatter = InputFormatter("bert", message_format="flat", processor=processor)
        assert formatter.system_prompt_failure() is not None
        assert formatter.system_prompt_failure({"chat_template": "with_system"}) is None
        # Verdicts for different kwargs must not serve each other from the cache
        assert formatter.system_prompt_failure() is not None

    def test_probe_supports_per_call_inline_template(self):
        """Per-call inline chat_template strings must be probed even when processor.chat_template is None."""
        formatter = InputFormatter("bert", message_format="flat", processor=FakeProcessor(None))
        assert formatter.system_prompt_failure() == "the model has no chat template"
        assert formatter.system_prompt_failure({"chat_template": SYSTEM_AND_USER_TEMPLATE}) is None
        assert "does not reach the rendered prompt" in formatter.system_prompt_failure(
            {"chat_template": USER_AND_ASSISTANT_TEMPLATE}
        )
        # Without a processor at all, an inline template still cannot be rendered
        assert (
            InputFormatter("bert").system_prompt_failure({"chat_template": SYSTEM_AND_USER_TEMPLATE})
            == "the model has no chat template"
        )

    def test_probe_reruns_after_template_or_format_change(self):
        """Replacing a template, mutating a named-template dict in place, or changing message_format invalidates the cache."""
        processor = FakeProcessor(USER_AND_ASSISTANT_TEMPLATE)
        formatter = InputFormatter("bert", processor=processor)
        assert formatter.system_prompt_failure() is not None
        processor.chat_template = SYSTEM_AND_USER_TEMPLATE
        assert formatter.system_prompt_failure() is None

        named_processor = FakeProcessor({"default": USER_AND_ASSISTANT_TEMPLATE})
        named_formatter = InputFormatter("bert", message_format="flat", processor=named_processor)
        assert named_formatter.system_prompt_failure() is not None
        named_processor.chat_template["default"] = SYSTEM_AND_USER_TEMPLATE
        assert named_formatter.system_prompt_failure() is None

        structured_template = "{% for m in messages %}{{ m.content[0].text }}\n{% endfor %}"
        format_formatter = InputFormatter("bert", message_format="flat", processor=FakeProcessor(structured_template))
        assert format_formatter.system_prompt_failure() is not None
        format_formatter.message_format = "structured"
        assert format_formatter.system_prompt_failure() is None

    def test_failure_distinguishes_dropped_raised_and_missing_template(self):
        dropped = InputFormatter("bert", processor=FakeProcessor(USER_AND_ASSISTANT_TEMPLATE))
        assert "does not reach the rendered prompt" in dropped.system_prompt_failure()

        raised = InputFormatter("bert", processor=FakeProcessor(SYSTEM_REJECTING_TEMPLATE))
        failure = raised.system_prompt_failure()
        assert "it raised TemplateError" in failure
        assert "System role not supported" in failure

        assert InputFormatter("bert").system_prompt_failure() == "the model has no chat template"
        assert InputFormatter("bert", processor=FakeProcessor(None)).system_prompt_failure() == (
            "the model has no chat template"
        )
        assert (
            InputFormatter("bert", processor=FakeProcessor(SYSTEM_AND_USER_TEMPLATE)).system_prompt_failure() is None
        )

    def test_probe_caches_repeated_calls(self):
        """Repeated calls with an unchanged template and kwargs hit the cache without re-rendering."""
        calls = 0

        class CountingProcessor(FakeProcessor):
            def apply_chat_template(self, messages, tokenize=False, chat_template=None, **kwargs):
                nonlocal calls
                calls += 1
                return super().apply_chat_template(messages, tokenize=tokenize, chat_template=chat_template, **kwargs)

        formatter = InputFormatter("bert", processor=CountingProcessor(SYSTEM_AND_USER_TEMPLATE))
        assert formatter.system_prompt_failure() is None
        assert calls == 2
        assert formatter.system_prompt_failure() is None
        assert calls == 2


class TestHasPairRoles:
    @pytest.mark.parametrize(
        ("messages_batch", "expected"),
        [
            ([[{"role": "query", "content": "q"}, {"role": "document", "content": "d"}]], True),
            # One pair anywhere in the batch is enough, its content would be dropped just the same
            (
                [
                    [{"role": "user", "content": "hi"}],
                    [{"role": "query", "content": "q"}, {"role": "document", "content": "d"}],
                ],
                True,
            ),
            # One pair role alone is not a pair, e.g. a hand-written query message with no document
            ([[{"role": "query", "content": "q"}]], False),
            ([[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]], False),
            ([[{"content": "no role at all"}]], False),
            ([], False),
        ],
    )
    def test_batches(self, messages_batch, expected):
        assert InputFormatter("bert").has_pair_roles(messages_batch) is expected

    def test_covers_non_text_pairs(self):
        """Non-text pairs reach pair_to_messages by a different route, but take the same roles."""
        formatter = InputFormatter("bert")
        messages = formatter.pair_to_messages((Image.new("RGB", (4, 4)), "a document"))
        assert formatter.has_pair_roles([messages]) is True
