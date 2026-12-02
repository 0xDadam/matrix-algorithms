#set document(
  title: "Kompresja macierzy obrazów metodą SVD",
  author: "Zespół projektowy",
  date: datetime.today(),
)
#set page(paper: "a4", margin: 2cm)
#set text(font: "Libertinus Serif", lang: "pl", size: 10.5pt)
#set heading(numbering: "1.1")
#set par(justify: true, leading: 0.65em)

#align(center)[
  #text(size: 18pt, weight: "bold")[Kompresja macierzy obrazów metodą SVD]
  #v(0.7cm)
  #text(size: 13pt)[Rekurencyjny podział macierzy i aproksymacja niskiego rzędu]
  #v(1.2cm)
  Laboratorium z algorytmów macierzowych
  #v(0.3cm)
  #datetime.today().display("[day].[month].[year]")
]

= Cel i zakres

Celem pierwszej części zadania jest przygotowanie kolorowego obrazu jako
trzech macierzy liczbowych oraz implementacja rekurencyjnej kompresji
bloków przez obcięty rozkład SVD. Wynikiem kompresji jest drzewo, którego
liście przechowują czynniki aproksymacji niskiego rzędu, a węzły
wewnętrzne odpowiadają podziałowi bloku na cztery kwadranty.

W tej części raportu opisano algorytm, implementację, wejściowy obraz
i widma osobliwe jego kanałów H, S i V. Wizualizacje drzewa, porównanie
wariantów parametrów oraz eksperymenty kompresji należą do kolejnej części.

= Obraz i macierze kanałów

Jako dane wejściowe wykorzystano obraz `resources/zdjecie_macierz2.png`.
Obraz ma rozmiar $512 times 512$ pikseli, a więc $N=2^9$. Wejściowy plik
zawiera kanał alfa o stałej wartości $255$. Zachowano oryginał RGB,
a do analizy obraz przekształcono z RGB do HSV. Kanały H, S i V są
macierzami $512 times 512$ zapisanymi w 8-bitowym zakresie $[0,255]$.
W kanale H ten zakres koduje cykliczną barwę, natomiast S i V oznaczają
odpowiednio nasycenie i jasność.

#figure(
  image("generated/original_rgb.png", width: 72%),
  caption: [Oryginalny obraz RGB przed konwersją do HSV.],
)

#figure(
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 8pt,
    image("generated/channel_H.png", width: 100%),
    image("generated/channel_S.png", width: 100%),
    image("generated/channel_V.png", width: 100%),
  ),
  caption: [Wizualizacje kanałów H, S i V.],
)

Kanał H przedstawiono jako odcienie z nasyceniem pochodzącym z obrazu
i pełną jasnością. Dzięki temu piksele o zerowym nasyceniu nie otrzymują
sztucznego, widocznego odcienia. Kanały S i V są pokazane jako mapy
w skali szarości. Nie zmienia to danych macierzy używanych w analizie;
surowe płaszczyzny HSV zapisano również jako `channel_H_gray.png`,
`channel_S_gray.png` i `channel_V_gray.png`.

Kanały HSV są analizowane niezależnie. Dla każdej macierzy $A$ obliczono
wartości osobliwe $sigma_1 >= sigma_2 >= dots >= sigma_512$ za pomocą
`numpy.linalg.svd` z `compute_uv=False`. Wykresy wykorzystują skalę
logarytmiczną osi wartości, aby uwidocznić również mniejsze wartości.

#figure(
  image("generated/singular_values_H.png", width: 100%),
  caption: [Wartości osobliwe macierzy kanału H.],
)

#figure(
  image("generated/singular_values_S.png", width: 100%),
  caption: [Wartości osobliwe macierzy kanału S.],
)

#figure(
  image("generated/singular_values_V.png", width: 100%),
  caption: [Wartości osobliwe macierzy kanału V.],
)

Wybrane wartości z pełnych widm:

#table(
  columns: (1fr, 1fr, 1fr, 1fr),
  inset: 5pt,
  stroke: .5pt,
  table.header([Kanał], [$sigma_1$], [$sigma_256$], [$sigma_512$]),
  [H], [67717.1584], [88.5987], [$2.7883 times 10^(-2)$],
  [S], [28932.8252], [269.6750], [$1.1852 times 10^(-1)$],
  [V], [39817.5104], [134.5035], [$5.9770 times 10^(-3)$],
)

= Opis algorytmu

Dla bloku $B$ wyznaczane są wartości osobliwe i wektory osobliwe.
Jeżeli blok ma rozmiar większy niż $r$, sprawdzana jest wartość
$sigma_(r+1)$. Gdy $sigma_(r+1) < delta$, blok zostaje zapisany jako
aproksymacja rzędu co najwyżej $r$:

$ B approx U_r Sigma_r V_r^T. $

W przeciwnym razie blok jest dzielony na cztery równe kwadranty, a każdy
z nich jest przetwarzany rekurencyjnie. Jeżeli $r$ jest nie mniejsze niż
liczba dostępnych wartości osobliwych, blok jest reprezentowany dokładnie.
Zatrzymuje to rekurencję dla najmniejszych bloków. Równość
$sigma_(r+1) = delta$ nie spełnia warunku akceptacji i prowadzi do dalszego
podziału.

Liść przechowuje macierze $U_r$ oraz $Sigma_r V_r^T$ zamiast pełnej
macierzy bloku. Węzeł wewnętrzny przechowuje cztery poddrzewa w kolejności:
lewy górny, prawy górny, lewy dolny i prawy dolny blok.

Pseudokod:

```text
CreateTree(A, r, delta):
    sprawdź, czy A jest skończoną macierzą kwadratową
    sprawdź, czy rozmiar A jest dodatnią potęgą 2
    sprawdź, czy r >= 1 oraz delta >= 0
    zwróć CompressMatrix(A, r, delta)

CompressMatrix(B, r, delta):
    (U, sigma, Vt) := SVD(B)
    q := min(r, liczba wartości osobliwych)

    jeśli q = liczba wartości osobliwych
       lub sigma[r+1] < delta:
        zwróć liść (U[:, 1:q], diag(sigma[1:q]) * Vt[1:q, :])

    podziel B na B11, B12, B21, B22
    zwróć węzeł:
        CompressMatrix(B11, r, delta),
        CompressMatrix(B12, r, delta),
        CompressMatrix(B21, r, delta),
        CompressMatrix(B22, r, delta)
```

W implementacji indeksowanie tablic zaczyna się od zera, dlatego warunek
na $sigma_(r+1)$ odwołuje się do elementu o indeksie `r`.

= Implementacja

Funkcja `compress(matrix, rank, delta)` sprawdza założenia wejściowe
i zwraca obiekt `CompressionNode`. Rekurencyjna funkcja oblicza
zredukowany rozkład SVD bloku, zachowuje w liściu nie więcej niż `rank`
składowych, a w przeciwnym razie tworzy cztery poddrzewa.

```python
def _compress_block(block, rank, delta):
    rows, columns = block.shape
    left, singular_values, right = np.linalg.svd(
        block, full_matrices=False
    )
    retained_rank = min(rank, singular_values.size)

    if (
        retained_rank == singular_values.size
        or singular_values[rank] < delta
    ):
        return CompressionNode(
            shape=block.shape,
            left_factor=left[:, :retained_rank],
            right_factor=(
                singular_values[:retained_rank, None]
                * right[:retained_rank, :]
            ),
        )

    half_rows, half_columns = rows // 2, columns // 2
    children = (
        _compress_block(block[:half_rows, :half_columns], rank, delta),
        _compress_block(block[:half_rows, half_columns:], rank, delta),
        _compress_block(block[half_rows:, :half_columns], rank, delta),
        _compress_block(block[half_rows:, half_columns:], rank, delta),
    )
    return CompressionNode(shape=block.shape, children=children)
```

Funkcja NumPy oblicza zredukowany SVD dla każdego odwiedzanego bloku;
w liściu zapisywane są jedynie czynniki dla pierwszych `rank` składowych.
Pełne widmo kanałów na wykresach jest wyznaczane niezależnie od kompresji,
na oryginalnej macierzy kanału.

Pliki graficzne i zestawienie pełnych widm można odtworzyć poleceniem:

```text
uv run python -m src.matrix_algorithms.lab3.generate_report_assets
```
