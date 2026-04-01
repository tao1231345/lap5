import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def bai_1() -> np.ndarray:
    print_section("BAI 1. THONG KE MO TA TREN DU LIEU DIEM SINH VIEN")
    scores = np.array([
        [7.5, 8.0, 6.5, 9.0],
        [6.0, 7.0, 7.5, 8.0],
        [8.5, 9.0, 8.0, 9.5],
        [5.5, 6.0, 6.5, 7.0],
        [9.0, 8.5, 9.5, 8.0],
    ])

    avg_all = np.mean(scores)
    avg_students = np.mean(scores, axis=1)
    avg_subjects = np.mean(scores, axis=0)
    best_student = np.argmax(avg_students)

    print("Ma tran diem:\n", scores)
    print("Diem trung binh toan bo ma tran:", round(avg_all, 2))
    print("Diem trung binh tung sinh vien:", np.round(avg_students, 2))
    print("Diem trung binh tung mon:", np.round(avg_subjects, 2))
    print("Diem cao nhat:", np.max(scores))
    print("Diem thap nhat:", np.min(scores))
    print("Do lech chuan tung mon:", np.round(np.std(scores, axis=0), 2))
    print(
        f"Sinh vien co diem trung binh cao nhat la sinh vien thu {best_student + 1} "
        f"voi diem {avg_students[best_student]:.2f}"
    )
    print(
        "Nhan xet: Thong ke mo ta giup tom tat nhanh bo diem va phat hien duoc "
        "sinh vien noi bat cung nhu cac gia tri bien."
    )
    return scores


def bai_2(scores: np.ndarray) -> None:
    print_section("BAI 2. CHUAN HOA DU LIEU BANG BROADCASTING")
    mean_col = np.mean(scores, axis=0)
    std_col = np.std(scores, axis=0)
    z_scores = (scores - mean_col) / std_col

    min_col = np.min(scores, axis=0)
    max_col = np.max(scores, axis=0)
    minmax_scores = (scores - min_col) / (max_col - min_col)

    print("Vector trung binh tung mon:", np.round(mean_col, 2))
    print("Vector do lech chuan tung mon:", np.round(std_col, 2))
    print("Ma tran Z-score:\n", np.round(z_scores, 2))
    print("Trung binh cac cot sau chuan hoa Z-score:", np.round(np.mean(z_scores, axis=0), 10))
    print("Ma tran Min-Max [0, 1]:\n", np.round(minmax_scores, 2))
    print(
        "Nhan xet: Broadcasting cho phep tru vector trung binh va chia vector do lech chuan "
        "cho toan bo ma tran ma khong can lap tung cot."
    )


def bai_3() -> None:
    print_section("BAI 3. PHAN TICH DOANH THU BANG PHEP TOAN MA TRAN")
    quantity = np.array([
        [10, 12, 9, 14],
        [5, 7, 8, 6],
        [20, 18, 25, 22],
    ])
    price = np.array([15000, 25000, 10000])

    revenue = quantity * price.reshape(3, 1)
    sum_product = np.sum(revenue, axis=1)
    sum_day = np.sum(revenue, axis=0)
    ratio = sum_product / np.sum(sum_product)

    print("So luong ban ra:\n", quantity)
    print("Gia tung san pham:", price)
    print("Doanh thu tung san pham theo ngay:\n", revenue)
    print("Tong doanh thu tung san pham:", sum_product)
    print("Tong doanh thu tung ngay:", sum_day)
    print("Ngay co doanh thu cao nhat: Ngay", np.argmax(sum_day) + 1)
    print("Ty trong doanh thu tung san pham (%):", np.round(ratio * 100, 2))
    print(
        "Nhan xet: Du lieu ma tran giup tong hop doanh thu theo nhieu chieu, "
        "tu do de so sanh theo ngay va theo san pham."
    )


def bai_4() -> None:
    print_section("BAI 4. DAI SO TUYEN TINH CO BAN VOI NUMPY")
    A = np.array([
        [2, 1],
        [1, 3],
    ])
    B = np.array([
        [4, 2],
        [1, 5],
    ])
    b = np.array([5, 7])

    det_a = np.linalg.det(A)
    inv_a = np.linalg.inv(A)
    solution = np.linalg.solve(A, b)
    check = A @ solution

    print("Ma tran A:\n", A)
    print("Ma tran B:\n", B)
    print("A + B =\n", A + B)
    print("A - B =\n", A - B)
    print("A @ B =\n", A @ B)
    print("det(A) =", round(det_a, 2))
    print("A^-1 =\n", np.round(inv_a, 2))
    print("Nghiem he phuong trinh [x, y] =", np.round(solution, 4))
    print("Kiem tra A @ nghiem =", np.round(check, 4))
    print(
        "Giai thich: Ma tran khong kha nghich khi dinh thuc bang 0. Khi do, "
        "khong the tinh ma tran nghich dao va he co the vo nghiem hoac vo so nghiem."
    )


def bai_5() -> None:
    print_section("BAI 5. MO PHONG RANDOM WALK")
    np.random.seed(42)

    steps = np.random.choice([-1, 1], size=100)
    walk = np.cumsum(steps)

    print("10 vi tri dau tien:", walk[:10])
    print("Vi tri cuoi cung:", walk[-1])
    print("Vi tri lon nhat:", np.max(walk))
    print("Vi tri nho nhat:", np.min(walk))

    plt.figure(figsize=(10, 5))
    plt.plot(walk, color="tab:blue", linewidth=2)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.title("Random Walk 1 Chieu - 100 Buoc")
    plt.xlabel("Buoc")
    plt.ylabel("Vi tri")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("random_walk.png", dpi=150)
    plt.close()

    steps_many = np.random.choice([-1, 1], size=(100, 100))
    walks_many = np.cumsum(steps_many, axis=1)
    final_positions = walks_many[:, -1]
    hit_10 = np.any(np.abs(walks_many) >= 10, axis=1)

    print("So walk ket thuc duong:", np.sum(final_positions > 0))
    print("So walk cham nguong |10|:", np.sum(hit_10))
    print(
        "Nhan xet: Random walk khong co xu huong co dinh vi moi buoc duoc chon ngau nhien, "
        "nen quy dao dao dong quanh 0. Dat seed giup tai lap ket qua khi chay lai."
    )
    print("Da luu bieu do tai file: random_walk.png")


def bai_6() -> None:
    print_section("BAI 6. QUY TRINH THU THAP VA CHUAN HOA DU LIEU NGHIEN CUU")
    print("Quy trinh thu thap du lieu de xuat:")
    print("1. Xac dinh muc tieu nghien cuu va bien can thu thap.")
    print("2. Xac dinh doi tuong khao sat la sinh vien nam 2 va nam 3.")
    print("3. Thiet ke phieu khao sat gom MaSV, Tuoi, GioiTinh, GioTuHoc, GioMangXaHoi, DiemTB.")
    print("4. Thu thap du lieu tho tu bieu mau truc tuyen va luu vao CSV/Excel.")
    print("5. Kiem tra du lieu thieu, trung lap, sai dinh dang va ngoai le.")
    print("6. Lam sach, chuan hoa va luu du lieu sach de phan tich.")

    data = {
        "MaSV": ["SV01", "SV02", "SV03", "SV03", "SV05", "SV06", "SV07", "SV08"],
        "Tuoi": [20, 21, 19, 19, None, 22, 35, 20],
        "GioiTinh": ["Nam", "Nữ", "nu", "nu", "Nam", "Nữ", "Nam", None],
        "GioTuHoc": [2.5, 3, None, 4, 2, 10, -1, 3.5],
        "GioMangXaHoi": [4, 5, 3.5, 3.5, 20, 2, 5, None],
        "DiemTB": [3.1, 2.8, 3.5, 3.5, 2.0, 3.8, 4.5, None],
    }
    df = pd.DataFrame(data)

    print("\nDu lieu ban dau:\n", df)
    print("Kich thuoc du lieu:", df.shape)
    print("So gia tri thieu theo cot:\n", df.isnull().sum())

    df_clean = df.drop_duplicates(subset="MaSV").copy()
    df_clean["GioiTinh"] = df_clean["GioiTinh"].replace({
        "nu": "Nữ",
        "Nữ": "Nữ",
        "Nam": "Nam",
    })
    df_clean["GioiTinh"] = df_clean["GioiTinh"].fillna("Khong ro")

    numeric_cols = ["Tuoi", "GioTuHoc", "GioMangXaHoi", "DiemTB"]
    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].mean())

    abnormal_conditions = {
        "Tuoi": df_clean["Tuoi"] > 30,
        "GioTuHoc": df_clean["GioTuHoc"] < 0,
        "GioMangXaHoi": df_clean["GioMangXaHoi"] > 12,
        "DiemTB": df_clean["DiemTB"] > 4.0,
    }

    print("\nDu lieu bat thuong duoc phat hien:")
    for col, condition in abnormal_conditions.items():
        abnormal_rows = df_clean.loc[condition, ["MaSV", col]]
        print(f"- {col}:\n{abnormal_rows if not abnormal_rows.empty else 'Khong co'}")

    for col, condition in abnormal_conditions.items():
        valid_mean = df_clean.loc[~condition, col].mean()
        df_clean.loc[condition, col] = valid_mean

    df_minmax = df_clean.copy()
    for col in numeric_cols:
        df_minmax[col] = (df_clean[col] - df_clean[col].min()) / (
            df_clean[col].max() - df_clean[col].min()
        )

    df_zscore = df_clean.copy()
    for col in numeric_cols:
        df_zscore[col] = (df_clean[col] - df_clean[col].mean()) / df_clean[col].std()

    print("\nDu lieu sau lam sach:\n", df_clean)
    print("\nDu lieu sau chuan hoa Min-Max:\n", df_minmax)
    print("\nDu lieu sau chuan hoa Z-score:\n", np.round(df_zscore, 3))

    print("\nNhan xet ngan:")
    print("- Khong nen phan tich truc tiep du lieu tho vi du lieu co the bi thieu, trung lap hoac sai lech.")
    print("- Can kiem tra du lieu thieu, trung va ngoai le de tranh ket qua thong ke bi meo.")
    print("- Min-Max phu hop khi can dua du lieu ve [0, 1], thuong dung cho mo hinh nhay voi thang do.")
    print("- Z-score phu hop khi can so sanh muc do lech so voi trung binh va xu ly du lieu co don vi khac nhau.")
    print("- Chuan hoa du lieu tu nhieu nguon giup tang tinh dong nhat va do tin cay cua nghien cuu.")


def main() -> None:
    scores = bai_1()
    bai_2(scores)
    bai_3()
    bai_4()
    bai_5()
    bai_6()


if __name__ == "__main__":
    main()
