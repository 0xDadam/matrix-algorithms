#set document(
  title: "Algebra na macierzach hierarchicznych (H-macierzach)",
  author: "Adam Janiczek, Hubert Myśliwiec",
  date: datetime.today(),
)
#set page(paper: "a4", margin: 2cm)
#set text(font: "Libertinus Serif", lang: "pl", size: 10.5pt)
#set heading(numbering: "1.1")
#set par(justify: true, leading: 0.65em)

#align(center)[
  #text(size: 18pt, weight: "bold")[Algebra na macierzach hierarchicznych]
  #v(0.7cm)
  #text(size: 13pt)[Mnożenie H-macierzy przez wektor oraz przez samą siebie dla topologii siatki 3D]
  #v(1.2cm)
  Laboratorium z algorytmów macierzowych

  Adam Janiczek, Hubert Myśliwiec
  #v(0.3cm)
  #datetime.today().display("[day].[month].[year]")
]

= Cel i zakres

Celem zadania jest wygenerowanie macierzy opisujących topologię trójwymiarowej
siatki zbudowanej z elementów sześciennych o wymiarach $2^k times 2^k times 2^k$
dla $k in {2, 3, 4}$ (co odpowiada macierzom rozmiaru $N = 2^(3k) in {64, 512, 4096}$),
skompresowanie ich do postaci drzewa czwórkowego (H-macierzy) z wykorzystaniem
procedury z poprzedniego laboratorium oraz implementacja podstawowych operacji
algebry na macierzach hierarchicznych:
- mnożenia H-macierzy przez wektor ($y = H x$),
- dodawania dwóch H-macierzy ($C = A + B$) jako operacji pomocniczej,
- mnożenia H-macierzy przez samą siebie ($H^2 = H dot H$).

Dla każdego rozmiaru $N = 2^(3k)$ wyznaczono wizualizację struktury blokowej
H-macierzy, zmierzono czas wykonania obu operacji mnożenia, dopasowano krzywe
potęgowe $T(N) = alpha N^beta$ w celu wyznaczenia złożoności eksperymentalnej
oraz zweryfikowano poprawność obliczeń względem macierzy gęstych w normie
euklidesowej i Frobeniusa.

= Generacja i kompresja macierzy topologii siatki 3D

Rozważana jest trójwymiarowa siatka sześcienna o boku $s = 2^k$, zawierająca
łącznie $N = s^3 = 2^(3k)$ wierzchołków. Każdy wierzchołek o współrzędnych
$(x, y, z) in {0, dots, s - 1}^3$ mapowany jest na indeks liniowy wiersza:

$ "idx"(x, y, z) = (z dot s + y) dot s + x. $

W wierszu odpowiadającym wierzchołkowi $(x, y, z)$ umieszczane są losowe
niezerowe wartości z przedziału $[0.2, 1.0]$ na przekątnej oraz w kolumnach
odpowiadających bezpośrednim sąsiadom w 6-sąsiedztwie von Neumanna
($plus.minus x, plus.minus y, plus.minus z$). Liczba niezerowych elementów wynosi
odpowiednio $352$ (dla $k=2$), $3\,200$ (dla $k=3$) oraz $27\,136$ (dla $k=4$).

Kompresję przeprowadzono za pomocą funkcji `create_tree` z laboratorium 3
z maksymalną rangą liścia $r = 8$ oraz progiem dopuszczalności $delta = 10^(-8)$.
Dzięki hierarchicznej strukturze sąsiedztwa w przestrzeni 3D duże bloki
poza pasmami oddziaływań są natychmiast reprezentowane jako liście zerowe
($0 "B"$), natomiast bloki leżące wzdłuż głównej przekątnej oraz pasm sąsiedztwa
w kierunkach $y$ (przesunięcie o $2^k$) i $z$ (przesunięcie o $2^(2k)$)
kompresowane są w czynnikach niskiego rzędu.

#figure(
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 8pt,
    image("generated/hmatrix_k2_N64.png", width: 100%),
    image("generated/hmatrix_k3_N512.png", width: 100%),
    image("generated/hmatrix_k4_N4096.png", width: 100%),
  ),
  caption: [Struktura blokowa skompresowanej H-macierzy siatki 3D dla $k=2$ ($N=64$), $k=3$ ($N=512$) oraz $k=4$ ($N=4096$).],
)

= Teoria i pseudokody algebry na H-macierzach

Niech każdy węzeł drzewa $v$ reprezentuje podmacierz o wymiarach $h times w$.
Węzeł jest albo liściem zerowym ($"rank" = 0$), albo liściem niskiego rzędu
przechowującym czynniki $U in RR^(h times q)$ oraz $V in RR^(q times w)$
(gdzie $V = Sigma_q V_q^T$, $q <= r$), albo węzłem wewnętrznym podzielonym na
cztery kwadranty $v_(11), v_(12), v_(21), v_(22)$.

== Mnożenie H-macierzy przez wektor

Gdy węzeł $v$ jest niezerowym liściem, iloczyn $(U V) x$ obliczany jest
od prawej do lewej strony jako $U dot (V dot x)$. Unika to odtwarzania pełnego
bloku $h times w$ i redukuje koszt z $O(h w)$ do $O(q (h + w))$. W węźle
wewnętrznym wektor $x$ dzielony jest na dwie równe połowy $x_1, x_2$, a wynik
składany jest blokowo.

```text
MatrixVectorMult(v, x):
    jeśli v jest liściem:
        jeśli v.rank == 0:
            zwróć wektor zerowy o długości v.rows
        zwróć v.U * (v.V * x)

    podziel x na górną połowę x1 oraz dolną połowę x2
    y1 := MatrixVectorMult(v.c11, x1) + MatrixVectorMult(v.c12, x2)
    y2 := MatrixVectorMult(v.c21, x1) + MatrixVectorMult(v.c22, x2)
    zwróć [y1; y2]
```

== Dodawanie H-macierzy i podział liścia na kwadranty

Dodawanie $A + B$ występuje bezpośrednio jako składnik sum cząstkowych
w mnożeniu blokowym $2 times 2$. Rozróżniamy trzy przypadki strukturalne:
1. *Dwa liście niezerowe:* $U_A V_A + U_B V_B = mat(U_A, U_B) mat(V_A; V_B)$.
   Aby zapobiec niekontrolowanemu wzrostowi rangi, sklejone czynniki są
   rekompresowane (rozkład QR czynników i małe SVD rdzenia) do rangi co najwyżej $r$.
2. *Dwa węzły wewnętrzne:* rekurencyjne dodanie odpowiadających sobie ćwiartek.
3. *Przypadek mieszany (liść oraz węzeł wewnętrzny):* w celu uzgodnienia
   wymiarów liść $A = U V$ dzielony jest na cztery podliście poprzez podział
   poziomy macierzy $U = mat(U'; U'')$ oraz pionowy macierzy $V = mat(V', V'')$:
   $A = mat(U' V', U' V''; U'' V', U'' V'').$

```text
SplitLeafIntoQuadrants(leaf):
    podziel poziomo leaf.U na U_top, U_bot
    podziel pionowo leaf.V na V_left, V_right
    zwróć (U_top * V_left, U_top * V_right, U_bot * V_left, U_bot * V_right)

MatrixMatrixAdd(A, B, r, delta):
    jeśli A i B są liśćmi:
        jeśli A.rank == 0: zwróć kopię B
        jeśli B.rank == 0: zwróć kopię A
        U_cat := [A.U, B.U];  V_cat := [A.V; B.V]
        zwróć RecompressFactors(U_cat, V_cat, r, delta)
    jeśli A jest liściem i B ma dzieci:
        (A11, A12, A21, A22) := SplitLeafIntoQuadrants(A)
        zwróć węzeł z sumami (A_ij + B_ij) dla i,j in {1, 2}
    jeśli A ma dzieci i B jest liściem:
        symetrycznie podziel B na kwadranty i dodaj do dzieci A
    zwróć węzeł z sumami MatrixMatrixAdd(A_ij, B_ij, r, delta)
```

== Mnożenie H-macierzy przez H-macierz

Gdy oba argumenty są liśćmi niezerowymi, iloczyn $(U_A V_A)(U_B V_B)$ realizowany
jest z nawiasowaniem $U_A (V_A U_B) V_B$, gdzie macierz pośrednia $M = V_A U_B$
ma niewielki wymiar $q_A times q_B$. W przypadku mieszanym (liść i węzeł
wewnętrzny) liść jest rozcinany procedurą `SplitLeafIntoQuadrants`, co sprowadza
obliczenia do klasycznego mnożenia blokowego $2 times 2$.

```text
MatrixMatrixMult(A, B, r, delta):
    jeśli A i B są liśćmi:
        jeśli A.rank == 0 lub B.rank == 0:
            zwróć liść zerowy o wymiarach (A.rows, B.cols)
        M := A.V * B.U                  // mała macierz (q_A x q_B)
        zwróć RecompressFactors(A.U * M, B.V, r, delta)

    jeśli A jest liściem i B ma dzieci:
        A_quads := SplitLeafIntoQuadrants(A)
        B_quads := (B.c11, B.c12, B.c21, B.c22)
    w przeciwnym razie jeśli A ma dzieci i B jest liściem:
        A_quads := (A.c11, A.c12, A.c21, A.c22)
        B_quads := SplitLeafIntoQuadrants(B)
    w przeciwnym razie:
        A_quads := (A.c11, A.c12, A.c21, A.c22)
        B_quads := (B.c11, B.c12, B.c21, B.c22)

    C11 := MatrixMatrixAdd(MatrixMatrixMult(A11, B11), MatrixMatrixMult(A12, B21))
    C12 := MatrixMatrixAdd(MatrixMatrixMult(A11, B12), MatrixMatrixMult(A12, B22))
    C21 := MatrixMatrixAdd(MatrixMatrixMult(A21, B11), MatrixMatrixMult(A22, B21))
    C22 := MatrixMatrixAdd(MatrixMatrixMult(A21, B12), MatrixMatrixMult(A22, B22))
    zwróć węzeł(C11, C12, C21, C22)
```

= Najważniejsze fragmenty implementacji

Operacje algebraiczne umieszczono w module `src/matrix_algorithms/lab4/hmatrix_algebra.py`,
korzystając bezpośrednio ze struktury `CompressionNode` z laboratorium 3.

```python
def _matvec_recursive(node: CompressionNode, x: FloatMatrix) -> FloatMatrix:
    if node.is_leaf:
        if node.is_zero_leaf:
            return np.zeros((node.shape[0], x.shape[1]), dtype=np.float64)
        assert node.left_factor is not None and node.right_factor is not None
        return node.left_factor @ (node.right_factor @ x)

    assert node.children is not None
    half_cols = node.shape[1] // 2
    x1, x2 = x[:half_cols, :], x[half_cols:, :]
    a11, a12, a21, a22 = node.children
    y1 = _matvec_recursive(a11, x1) + _matvec_recursive(a12, x2)
    y2 = _matvec_recursive(a21, x1) + _matvec_recursive(a22, x2)
    return np.vstack((y1, y2))


def split_leaf_into_quadrants(leaf: CompressionNode):
    rows, cols = leaf.shape
    half_r, half_c = rows // 2, cols // 2
    q_shapes = (
        (half_r, half_c),
        (half_r, cols - half_c),
        (rows - half_r, half_c),
        (rows - half_r, cols - half_c),
    )
    if leaf.is_zero_leaf:
        return tuple(CompressionNode(shape=s, rank=0) for s in q_shapes)

    u_top, u_bot = leaf.left_factor[:half_r, :], leaf.left_factor[half_r:, :]
    v_left, v_right = leaf.right_factor[:, :half_c], leaf.right_factor[:, half_c:]
    return (
        _make_leaf_from_factors(q_shapes[0], u_top.copy(), v_left.copy()),
        _make_leaf_from_factors(q_shapes[1], u_top.copy(), v_right.copy()),
        _make_leaf_from_factors(q_shapes[2], u_bot.copy(), v_left.copy()),
        _make_leaf_from_factors(q_shapes[3], u_bot.copy(), v_right.copy()),
    )


def matrix_matrix_mult(a: CompressionNode, b: CompressionNode, rank: int, delta: float):
    out_shape = (a.shape[0], b.shape[1])
    if a.is_leaf and b.is_leaf:
        if a.is_zero_leaf or b.is_zero_leaf:
            return CompressionNode(shape=out_shape, rank=0)
        inner = a.right_factor @ b.left_factor
        if not np.any(inner):
            return CompressionNode(shape=out_shape, rank=0)
        if inner.shape[0] <= inner.shape[1]:
            new_left, new_right = a.left_factor @ inner, b.right_factor.copy()
        else:
            new_left, new_right = a.left_factor.copy(), inner @ b.right_factor
        return _recompress_concatenated_factors(out_shape, new_left, new_right, rank, delta)

    if a.is_leaf and not b.is_leaf:
        if a.is_zero_leaf:
            return CompressionNode(shape=out_shape, rank=0)
        return _multiply_quadrants(out_shape, split_leaf_into_quadrants(a), b.children, rank, delta)

    if not a.is_leaf and b.is_leaf:
        if b.is_zero_leaf:
            return CompressionNode(shape=out_shape, rank=0)
        return _multiply_quadrants(out_shape, a.children, split_leaf_into_quadrants(b), rank, delta)

    return _multiply_quadrants(out_shape, a.children, b.children, rank, delta)
```

= Wyniki eksperymentów i złożoność obliczeniowa

Eksperymenty przeprowadzono dla $k in {2, 3, 4}$ ($N in {64, 512, 4096}$).
W celu sprawdzenia dokładności obliczeń wywołano dekonstrukcję macierzy
gęstej `tree.reconstruct()` i porównano wyniki z klasycznym mnożeniem
macierzy gęstych za pomocą sumy kwadratów różnic:
- dla wektora: $\vert{}\vert{}A x - H x\vert{}\vert{}_2^2 = sum_i (A x_i - H x_i)^2$,
- dla kwadratu macierzy: $\vert{}\vert{}A^2 - H^2\vert{}\vert{}_F^2 = sum_(i,j) (A^2_(i j) - H^2_(i j))^2$.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    inset: 4pt,
    stroke: .5pt,
    align: (right, right, right, right, right, right, right, right),
    table.header(
      [$k$], [$N = 2^(3k)$], [Liście (zera)], [CR (f64)],
      [$t(H x)$ [ms]], [$t(H^2)$ [ms]],
      [$\vert{}\vert{}A x - H x\vert{}\vert{}_2^2$], [$\vert{}\vert{}A^2 - H^2\vert{}\vert{}_F^2$]
    ),
    [2], [64], [46 (18)], [1.33$times$], [0.083], [8.831], [$1.16 times 10^(-28)$], [$4.05 times 10^(-27)$],
    [3], [512], [508 (220)], [5.57$times$], [0.989], [153.494], [$3.43 times 10^(-27)$], [$2.96 times 10^(-17)$],
    [4], [4096], [6 886 (3 942)], [52.51$times$], [11.699], [1760.568], [$8.90 times 10^(-27)$], [$3.73 times 10^(-25)$],
  ),
  caption: [Zestawienie struktury skompresowanej macierzy, czasów wykonania oraz błędów aproksymacji dla $k in {2, 3, 4}$.],
)

== Dopasowanie krzywej $alpha N^beta$ i analiza wykresów

Do zmierzonych czasów wykonania dopasowano funkcję potęgową $T(N) = alpha N^beta$
metodą regresji liniowej w skali logarytmicznej ($\ln T = \ln alpha + \beta \ln N$):
- *Mnożenie H-macierzy przez wektor ($H dot x$):*
  $alpha = 5.89 times 10^(-7), quad beta = 1.190.$
- *Mnożenie H-macierzy przez samą siebie ($H dot H$):*
  $alpha = 4.75 times 10^(-5), quad beta = 1.273.$

#figure(
  image("generated/time_matvec.png", width: 88%),
  caption: [Zależność czasu mnożenia $H dot x$ od rozmiaru macierzy $N = 2^(3k)$ wraz z dopasowaniem $alpha N^beta$.],
)

#figure(
  image("generated/time_matmat.png", width: 88%),
  caption: [Zależność czasu mnożenia $H dot H$ od rozmiaru macierzy $N = 2^(3k)$ wraz z dopasowaniem $alpha N^beta$.],
)

== Wnioski

1. *Złożoność eksperymentalna:* Uzyskane wykładniki potęgowe wynoszą
   $beta = 1.190$ dla operacji macierz–wektor oraz $beta = 1.273$ dla operacji
   macierz–macierz. Jest to wynik spójny z teoretyczną złożonością algebry
   na macierzach hierarchicznych $O(N r log N)$ oraz $O(N r^2 log^2 N)$ — wzrost
   czasu jest niemal liniowy (z czynnikiem logarytmicznym), co stanowi
   fundamentalną przewagę nad złożonością $O(N^2)$ oraz $O(N^3)$ dla macierzy gęstych.
2. *Skalowanie kompresji wraz z rozmiarem siatki 3D:* Wraz ze wzrostem
   rozmiaru siatki z $k=2$ ($N=64$) do $k=4$ ($N=4096$) udział bloków zerowych
   poza pasmami oddziaływań lokalnych gwałtownie rośnie ($3942$ z $6886$ liści to
   liście zerowe), dzięki czemu współczynnik kompresji wzrasta z $1.33times$
   do $52.51times$.
3. *Dokładność obliczeń:* Błędy kwadratowe $\vert{}\vert{}A x - H x\vert{}\vert{}_2^2$ (rzędu $10^(-28)$–$10^(-27)$)
   oraz $\vert{}\vert{}A^2 - H^2\vert{}\vert{}_F^2$ (rzędu $10^(-27)$–$10^(-17)$) utrzymują się na poziomie
   precyzji zmiennoprzecinkowej `float64`, co potwierdza poprawność zarówno
   procedury podziału liści w przypadkach mieszanych, jak i rekompresji czynników SVD.

Wyniki oraz wykresy można odtworzyć poleceniem:

```text
uv run python -m src.matrix_algorithms.lab4.run_experiments
```