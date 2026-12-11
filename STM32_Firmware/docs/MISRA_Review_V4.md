# Giải trình phân tích tĩnh V4
Cppcheck 2.22.0 + addon MISRA; cùng cấu hình V3/V4, lọc Drivers và missingIncludeSystem, macro GCC 12.3.1 giả định. Xem hai báo cáo gốc trong docs và V3_baseline. Đếm dòng chứa `: style:`: 285 → 274 (giảm 11, 3,86%). 121/189 checkers, không critical errors; giới hạn phân tích nhánh vẫn tồn tại. Không phải chứng nhận MISRA.

| Nhóm | Số dòng V4 | Quyết định / điều kiện |
|---|---:|---|
| 2.5 | 70 | Giữ macro cấu hình sinh sẵn; kiểm tra phạm vi sử dụng nếu cần |
| 11.4 | 78 | Giữ truy cập thanh ghi CMSIS cần thiết; rà từng vị trí trước khi duyệt ngoại lệ |
| unusedFunction | 34 | Hàm ngắt/callback có thể được gọi gián tiếp; đối chiếu vector/link map; không mặc định tất cả là false positive |
| 8.7 | 22 | Giữ giao diện công khai cần cho tích hợp và startup; rà từng vị trí |
| 8.4 | 21 | Kiểm tra khai báo và mã sinh sẵn; chưa duyệt ngoại lệ toàn nhóm |
| 14.4 | 13 | Đánh giá macro HAL và điều kiện tự viết riêng |
| 21.1 | 5 | Giữ include guard sinh sẵn theo quyết định không sửa tiếp |
| Khác | 31 | Hoãn sửa, chưa xác nhận vô hại |

Không thấy dòng 10.6 trong báo cáo V4. Không thêm suppression để làm đẹp số liệu. Các giải trình là đề xuất rà soát, không phải ngoại lệ MISRA đã phê duyệt. Quyết định giữ V4 không đồng nghĩa mọi cảnh báo đã được xử lý. Không sử dụng làm thiết bị cứu hộ thực tế.
