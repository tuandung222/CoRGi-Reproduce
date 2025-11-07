
## Công việc đã làm (liên quan đến phần engineering)
- Cập nhật bước cuối của pipeline (Answer Synthesis): trả về bộ ba
  - Câu trả lời cuối cùng
  - Toạ độ bằng chứng ảnh hỗ trợ câu trả lời
  - Lời giải thích ngắn gọn (rationale) dựa trên vùng bằng chứng
- Cập nhật bước đầu của pipeline (Structured Reasoning):
  - Ép mô hình xuất JSON nhiều bước suy luận; mỗi bước có trường `needs_vision`
  - Áp dụng grammar‑constrained decoding (Transformers + lm‑format‑enforcer) để đảm bảo format JSON đúng schema
- Cập nhật ROI Extraction: chuyển sang batch inference thay cho tuần tự
- Cập nhật prompt: yêu cầu mô hình trả lời đúng ngôn ngữ người hỏi (giữ súc tích, đủ ý)
- Cập nhật mô hình mặc định: `Qwen/Qwen3‑VL‑4B‑Instruct` (bfloat16 mặc định, FlashAttention 2 khi khả dụng)
- Kiểm thử: chạy thử trên 10 instance từ bộ `5CD‑AI/Viet‑ShareGPT‑4o‑Puzzle‑VQA` (VQA giải đố tiếng Việt, link: https://huggingface.co/datasets/5CD-AI/Viet-ShareGPT-4o-Puzzle-VQA)

## Ghi nhận thử nghiệm
- Một số câu hỏi Toán/Vật lý hoặc dựa nặng vào OCR chỉ cần tổng quan ảnh; không cần vùng ROI cụ thể. Pipeline vẫn hoạt động, nhưng số ROI có thể ít hoặc không có là bình thường.

## Công việc sắp tới
- Tìm kiếm domain phù hợp để pipeline phát huy hiệu quả cao nhất
- Tiếp tục cải tiến pipeline:
  - Thay thế bước trích ROI + mô tả ROI bằng mô hình nhỏ/nhanh hơn (thay vì dùng VLM cho bước này)
