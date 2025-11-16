
#include <iostream>   
#include <vector>     
#include <string>    
#include <iomanip>    
#include <cmath>     
#include <random>     

using namespace std;


using Matrix = vector<vector<double>>; // Матрица как вектор строк
using Vector = vector<double>;         

// Структура для подсчёта арифметических операций
struct Ops {
	long long add = 0;  
	long long mul = 0;   
	long long divv = 0;   

	void reset() { add = mul = divv = 0; }       // сброс счётчиков
	long long total() const { return add + mul + divv; } // общее число операций
};

// Критерии остановки
enum StopCriterion {
	THEORETICAL = 1,   // критерий (18): ||x^(m)-x^(m-1)|| < eps1, eps1 = ((1-||B||)/||B||)*eps
	SIMPLE_DIFF = 2,   // простой критерий (19): ||x^(m)-x^(m-1)|| < eps
	RESIDUAL = 3    // невязка: ||A x^(m) - b|| < eps
};

// Максимальное число итераций — защитный ограничитель
const int MAX_ITERS = 100000;

// ------------------------ Вспомогательные функции ------------------------ //

// Норма вектора по максимуму (||v||_inf = max_i |v_i|)
double vecInfNorm(const Vector &v) {
	double m = 0.0;                       // начальное значение максимума
	for (double x : v) {                  // перебираем все компоненты
		double ax = fabs(x);              // берём модуль компоненты
		if (ax > m) m = ax;               // обновляем максимум, если нужно
	}
	return m;                             // возвращаем максимальную по модулю компоненту
}

// Норма матрицы ||M||_inf = max по строкам суммы модулей элементов
double matInfNorm(const Matrix &M) {
	double m = 0.0;                       // максимум по строкам
	for (const auto &row : M) {           // идём по строкам матрицы
		double s = 0.0;                   // сумма модулей в текущей строке
		for (double x : row) {            // по элементам строки
			s += fabs(x);                 // добавляем модуль элемента
		}
		if (s > m) m = s;                 // обновляем максимум по строкам
	}
	return m;                             // возвращаем норму матрицы
}

// Печать матрицы
void printMatrix(const Matrix &A, const string &name) {
	cout << name << ":\n";                
	cout.setf(ios::fixed);                // фиксированный формат вывода
	cout << setprecision(6);             
	for (const auto &row : A) {           // по строкам
		for (double x : row) {            // по элементам строки
			cout << setw(12) << x << " "; // печатаем элемент
		}
		cout << "\n";                    
	}
	cout << "\n";                         
}

// Печать вектора (по компонентам)
void printVector(const Vector &v, const string &name) {
	cout << name << ":\n";               
	cout.setf(ios::fixed);                
	cout << setprecision(9);            
	for (size_t i = 0; i < v.size(); ++i) {// по компонентам
		cout << "  x[" << i << "] = " << v[i] << "\n"; // печать индекса и значения
	}
	cout << "\n";                        
}

// Умножение матрицы B на вектор x: y = B * x 
Vector multMatVec(const Matrix &B, const Vector &x, Ops &ops) {
	size_t n = B.size();                  // размерность (кол-во строк)
	Vector y(n, 0.0);                     // результат, изначально нулевой
	for (size_t i = 0; i < n; ++i) {      // по строкам
		double s = 0.0;                   // сумма для i-й строки
		for (size_t j = 0; j < n; ++j) {  // по столбцам
			s += B[i][j] * x[j];          // добавляем B_ij * x_j
			ops.mul++;                   
			ops.add++;                    
		}
		y[i] = s;                         // записываем результат вектора
	}
	return y;                             
}

// Вычисление невязки r = A x - b 
Vector residual(const Matrix &A, const Vector &x, const Vector &b, Ops &ops) {
	size_t n = A.size();                  // размерность
	Vector r(n, 0.0);                     // вектор невязки
	for (size_t i = 0; i < n; ++i) {      // по строкам
		double s = 0.0;                   // (A x)_i
		for (size_t j = 0; j < n; ++j) {  // по столбцам
			s += A[i][j] * x[j];          // s += A_ij * x_j
			ops.mul++;                    
			ops.add++;                  
		}
		r[i] = s - b[i];                  // r_i = (A x)_i - b_i
		ops.add++;                       
	}
	return r;                            
}

// ------------------- Приведение Ax = b к виду x = Bx + c ------------------- //

// Строим B и c по формулам: bij = -aij/aii, ci = bi/aii, j != i, диагональ B — нули
// Возвращаем false, если на диагонали A встречается почти ноль.
bool toIterationForm(const Matrix &A, const Vector &b, Matrix &B, Vector &c, Ops &ops) {
	size_t n = A.size();                  // число строк (предполагаем квадратную матрицу)
	B.assign(n, Vector(n, 0.0));          // инициализируем B нулевой матрицей
	c.assign(n, 0.0);                     // инициализируем c нулевым вектором

	const double TINY = 1e-15;            // порог для "почти нуля" на диагонали

	for (size_t i = 0; i < n; ++i) {      // идём по диагональным элементам
		if (fabs(A[i][i]) < TINY) {       // проверяем, не слишком ли мал a_ii
			return false;                 // если да — считаем, что привести нельзя
		}
	}

	for (size_t i = 0; i < n; ++i) {      // по строкам A
		double aii = A[i][i];             // диагональный элемент a_ii
		for (size_t j = 0; j < n; ++j) {  // по столбцам
			if (i == j) {
				B[i][j] = 0.0;            // по условию диагональ B — нули
			}
			else {
				B[i][j] = -A[i][j] / aii; // bij = -aij / aii
				ops.divv++;               
				ops.mul++;               
				ops.add++;               
			}
		}
		c[i] = b[i] / aii;                // ci = bi / aii
		ops.divv++;                       
	}
	return true;                          
}

// --------------------- Подготовка нескольких входных данных --------------------- //

// Структура для хранения одной тестовой системы (A, b, описание)
struct SystemData {
	Matrix A;            // матрица A
	Vector b;            // правая часть b
	string description;  // текстовое описание 
};

// Функция, возвращающая несколько заранее заданных систем
vector<SystemData> buildPresets() {
	vector<SystemData> v;                 // вектор систем

	// Система 1: диагонально преобладающая 3x3 (быстрая сходимость)
	{
		Matrix A = {
			{10.0, -1.0,  2.0},
			{-1.0, 11.0, -1.0},
			{ 2.0, -1.0, 10.0}
		};
		Vector b = { 6.0, 25.0, -11.0 };
		string desc = "Система 1: диагонально преобладающая матрица 3x3 (ожидается быстрая сходимость).";
		v.push_back({ A, b, desc });        // добавляем в список
	}

	// Система 2: менее диагонально преобладающая (сходимость медленнее)
	{
		Matrix A = {
			{ 4.0,  -1.5,  0.5},
			{-1.0,   4.0, -1.5},
			{ 0.5,  -1.0,  4.0}
		};
		Vector b = { 1.0, 2.0, 3.0 };
		string desc = "Система 2: 3x3, диагональное преобладание слабее (сходимость медленнее).";
		v.push_back({ A, b, desc });
	}

	// Система 3: 4x4 с усиленной диагональю (другой размер, другая структура)
	{
		Matrix A = {
			{5.0, -1.0,  0.0,  0.0},
			{-1.0, 5.0, -1.0,  0.0},
			{0.0, -1.0, 5.0, -1.0},
			{0.0,  0.0, -1.0, 5.0}
		};
		Vector b = { 4.0, 3.0, 3.0, 4.0 };
		string desc = "Система 3: размер 4x4, трёхдиагональная матрица с хорошей диагональю.";
		v.push_back({ A, b, desc });
	}

	return v;                             // возвращаем список систем
}

// -------------------- Формирование начального приближения x^(0) ------------------- //


// 1 — нулевой вектор
// 2 — вектор из единиц
// 3 — начальное приближение равно правой части b
// 4 — случайный вектор (компоненты в интервале [-1, 1])
Vector makeInitialGuess(int type, const Vector &b) {
	size_t n = b.size();                  // размерность
	Vector x(n, 0.0);                     // базово — нули
	if (type == 1) {                      // вектор нулей
		// уже заполнен нулями
	}
	else if (type == 2) {               // вектор единиц
		for (size_t i = 0; i < n; ++i)    // по компонентам
			x[i] = 1.0;                   // присваиваем 1
	}
	else if (type == 3) {               // правая часть
		x = b;                            // копируем b
	}
	else if (type == 4) {               // случайный вектор
		std::mt19937_64 rng(1234567);     // генератор случайных чисел 
		std::uniform_real_distribution<double> dist(-1.0, 1.0); // равномерно в [-1,1]
		for (size_t i = 0; i < n; ++i)    // по компонентам
			x[i] = dist(rng);             // случайное значение
	}
	return x;                             // возвращаем начальное приближение
}

// ------------------------- Реализация метода простой итерации ------------------------ //

// Одна серия итераций для заданной системы и одного набора параметров.
// A, B, c — матрицы/вектор итерационной схемы.
// x0 — начальное приближение.
// eps — требуемая точность (10^-3 или 10^-6).
// crit — критерий остановки (THEORETICAL, SIMPLE_DIFF, RESIDUAL).
// normB — норма ||B||_inf (для eps1).
// printAll — печатать ли промежуточные результаты каждой итерации.
// opsTotal — сюда аккумулируем число операций.
void runSimpleIteration(const Matrix &A,
	const Matrix &B,
	const Vector &c,
	const Vector &x0,
	double eps,
	StopCriterion crit,
	double normB,
	bool printAll,
	Ops &opsTotal)
{
	size_t n = A.size();                  // размерность системы
	Vector x_prev = x0;                   // x^(0) — предыдущее приближение
	Vector x_cur = x0;                    // x^(k) — текущее (будем обновлять)
	int iter = 0;                         // счётчик итераций

	// Вычисляем eps1 для критерия, если это уместно
	double eps1 = eps;                    // базово eps1 = eps
	bool eps1_valid = false;              // флаг: корректно ли eps1 по формуле
	if (crit == THEORETICAL && normB > 0.0 && normB < 1.0) {
		eps1 = (1.0 - normB) / normB * eps; // eps1 = (1 - ||B||)/||B|| * eps
		eps1_valid = true;                 // можно теоретически обосновать
	}

	// Печатаем начальное приближение
	cout << "Начальное приближение x^(0):\n";
	printVector(x_prev, "x^(0)");
	cout << "Норма ||x^(0)||_inf = " << vecInfNorm(x_prev) << "\n\n";




	// Основной цикл итераций
	while (iter < MAX_ITERS) {           // пока не превысили максимум итераций
		++iter;                          // увеличиваем номер итерации

		// 1) Считаем x^(k) = B x^(k-1) + c
		Ops opsStep;                     // локальный счётчик операций на этом шаге
		Vector Bx = multMatVec(B, x_prev, opsStep); // B * x^(k-1)
		Vector x_new(n, 0.0);            // создаём вектор для нового приближения
		for (size_t i = 0; i < n; ++i) { // по компонентам
			x_new[i] = Bx[i] + c[i];     // x_i^(k) = (B x^(k-1))_i + c_i
			opsStep.add++;              
		}

		// 2) Считаем разность ||x^(k) - x^(k-1)||_inf для оценки сходимости
		Vector diff_vec(n, 0.0);         // вектор разности
		for (size_t i = 0; i < n; ++i) { // по компонентам
			diff_vec[i] = x_new[i] - x_prev[i]; // разность компонент
			opsStep.add++;             
		}
		double diff_norm = vecInfNorm(diff_vec); // норма разности

	

		// 3) Печать промежуточных результатов, если требуется
		if (printAll) {
			cout << "Итерация " << iter << ":\n";
			printVector(x_new, "x^(" + to_string(iter) + ")");
			cout << "  ||x^(" << iter << ") - x^(" << (iter - 1) << ")||_inf = " << diff_norm << "\n";
			if (eps1_valid && crit == THEORETICAL) {
				cout << "  eps1 (по теореме) = " << eps1 << "\n";
			}
		}

		// 4) Добавляем операции шага в общий счётчик
		opsTotal.add += opsStep.add;
		opsTotal.mul += opsStep.mul;
		opsTotal.divv += opsStep.divv;

		// 5) Проверяем критерий остановки по diff (и eps1, если нужно)
		bool stop = false;              // флаг остановки

		if (crit == THEORETICAL) {      // критерий 
			if (eps1_valid) {           // если eps1 корректно посчитан
				if (diff_norm < eps1)   // если ||x^m - x^(m-1)|| < eps1
					stop = true;        // останавливаемся
			}
			else {
				// Если eps1 некорректен (например ||B|| >= 1), формально теорема не применима,
				// но чтобы код работал, будем использовать как простой критерий diff < eps.
				if (diff_norm < eps)    // упрощённый вариант
					stop = true;
			}
		}
		else if (crit == SIMPLE_DIFF) { // простой критерий 
			if (diff_norm < eps)        // ||x^m - x^(m-1)|| < eps
				stop = true;            // останавливаемся
		}
		// Критерий по невязке RESIDUAL проверяется снаружи.

		// Обновляем x_prev на следующую итерацию
		x_prev = x_new;                 // x^(k) становится x^(k-1) для следующего шага
		x_cur = x_new;                 // сохраняем текущее приближение

		// Если мы не используем критерий по невязке, то проверка уже была
		if (stop && crit != RESIDUAL)   // если остановились и критерий не по невязке
			break;                      // выходим из цикла

		// Если критерий по невязке, то проверка будет сделана снаружи, там же и break
		if (crit == RESIDUAL) {
			// Ничего не делаем здесь — проверка будет в main.
		}
	}

	// Печатаем краткий итог по числу итераций
	cout << "Итераций выполнено: " << iter << "\n";
}

// --------------------------------------- main -------------------------------------- //

int main() {
	setlocale(LC_ALL, "Russian");
	ios::sync_with_stdio(false);
	cin.tie(nullptr);

	cout << "Практическое занятие 8.1. Метод простой итерации\n";
	cout << "Реализация строго по пунктам задания.\n\n";

	// 1. Привести несколько входных данных, показать их различия.
	// Строим несколько тестовых систем (A, b).
	vector<SystemData> systems = buildPresets(); // получаем вектор систем

	// Печатаем краткую информацию по системам
	cout << "Доступные системы (входные данные):\n";
	for (size_t i = 0; i < systems.size(); ++i) {
		cout << " " << (i + 1) << ") " << systems[i].description << "\n";
	}
	cout << "\nВыберите номер системы: ";
	size_t sysIndex = 0;                         // индекс выбранной системы
	cin >> sysIndex;                          
	if (sysIndex == 0 || sysIndex > systems.size()) {
		cout << "Некорректный номер системы.\n";
		return 0;
	}
	sysIndex--;                                  // перевoдим к индексации с 0

	// Достаём выбранную систему
	Matrix A = systems[sysIndex].A;              // матрица A
	Vector b = systems[sysIndex].b;              // вектор b
	string desc = systems[sysIndex].description; // описание

	// Печатаем выбранную систему
	cout << "\nВы выбрали: " << desc << "\n\n";
	printMatrix(A, "Матрица A");
	printVector(b, "Вектор b");

	// 2. Приводим систему к виду x = Bx + c
	Ops opsForm;                                 // счётчик операций для формирования B и c
	Matrix B;                                    
	Vector c;                                   
	if (!toIterationForm(A, b, B, c, opsForm)) { // вызываем приведение
		cout << "Не удалось привести систему к виду x = Bx + c (нулевая диагональ A).\n";
		return 0;
	}

	cout << "Система приведена к виду x = Bx + c.\n";
	printMatrix(B, "Матрица B");
	printVector(c, "Вектор c");

	// Вычисляем ||B||_inf для теоретических оценок
	double normB = matInfNorm(B);                // норма матрицы B
	cout << "||B||_inf = " << normB << "\n\n";

	// 3. Выбор начального приближения:
	cout << "Выберите тип начального приближения x^(0):\n";
	cout << " 1) вектор из нулей\n";
	cout << " 2) вектор из единиц\n";
	cout << " 3) вектор, равный правой части b\n";
	cout << " 4) случайный вектор\n";
	int initType = 1;
	cin >> initType;                             

	Vector x0 = makeInitialGuess(initType, b);   // формируем начальное приближение
	cout << "\nНачальное приближение сформировано.\n";
	printVector(x0, "x^(0)");

	// 4. Выбор точности: 10^-3 или 10^-6
	cout << "Выберите требуемую точность eps:\n";
	cout << " 1) eps = 1e-3\n";
	cout << " 2) eps = 1e-6\n";
	cout << " 3) ввести своё значение\n";
	int epsChoice = 1;
	cin >> epsChoice;                          
	double eps = 1e-3;                           // по умолчанию eps = 1e-3
	if (epsChoice == 1) {
		eps = 1e-3;                              // eps = 10^-3
	}
	else if (epsChoice == 2) {
		eps = 1e-6;                              // eps = 10^-6
	}
	else {
		cout << "Введите eps: ";                // запрос произвольной точности
		cin >> eps;                              // читаем eps
	}
	cout << "eps = " << eps << "\n\n";

	// 5. Выбор критерия окончания
	cout << "Выберите критерий окончания итераций:\n";
	cout << " 1) строгий (по теореме): ||x^(m) - x^(m-1)|| < eps1, eps1 = ((1 - ||B||)/||B||)*eps\n";
	cout << " 2) простой:             ||x^(m) - x^(m-1)|| < eps\n";
	cout << " 3) по невязке:         ||A x^(m) - b|| < eps\n";
	int critChoice = 1;
	cin >> critChoice;                           // читаем выбор
	StopCriterion crit = THEORETICAL;           // по умолчанию — теоретический
	if (critChoice == 1) crit = THEORETICAL;
	else if (critChoice == 2) crit = SIMPLE_DIFF;
	else                       crit = RESIDUAL;

	// 6. Спрашиваем, печатать ли промежуточные результаты каждой итерации
	cout << "Показывать промежуточные результаты каждой итерации? (0 - нет, 1 - да): ";
	int verbose = 1;
	cin >> verbose;                              // читаем флаг

	// 7. Запускаем метод простой итерации
	Ops opsTotal;                                // общий счётчик операций (итерации)
	opsTotal.reset();                            // сбрасываем

	// Печать пояснения по выбранному критерию
	if (crit == THEORETICAL) {
		cout << "\nВыбран критерий (18) с eps1, основанный на теореме для ||B|| < 1.\n";
	}
	else if (crit == SIMPLE_DIFF) {
		cout << "\nВыбран простой критерий (19) ||x^(m) - x^(m-1)|| < eps.\n";
		cout << "Теоретически надёжен при ||B|| <= 1/2, иначе возможна преждевременная остановка.\n";
	}
	else {
		cout << "\nВыбран критерий по невязке: ||A x^(m) - b|| < eps.\n";
	}
	cout << "\nНачинаем итерации...\n\n";

	

	// Инициализация
	Vector x_prev = x0;                          // x^(0)
	Vector x_cur = x0;                          // текущее приближение
	int iter = 0;                           // число итераций

	// Вычисляем eps1, если нужен теоретический критерий и ||B|| < 1
	double eps1 = eps;                         // по умолчанию eps1 = eps
	bool eps1_valid = false;                     // флаг корректности eps1
	if (crit == THEORETICAL && normB > 0.0 && normB < 1.0) {
		eps1 = (1.0 - normB) / normB * eps;      // eps1 = ((1 - ||B||)/||B||)*eps
		eps1_valid = true;                       // eps1 корректен согласно теореме
	}

	// Начальная невязка
	Ops opsRes;                                  // счётчик операций для невязки
	Vector r0 = residual(A, x_prev, b, opsRes);  // r = A x^(0) - b
	double resNorm0 = vecInfNorm(r0);            // ||r||_inf
	cout << "Начальная невязка ||A x^(0) - b||_inf = " << resNorm0 << "\n\n";

	// Цикл итераций
	while (iter < MAX_ITERS) {                   // пока не достигли лимита
		++iter;                                  // увеличиваем номер итерации

		// Шаг 1: x_new = B x_prev + c
		Ops opsStep;                             // счётчик операций на шаге
		Vector Bx = multMatVec(B, x_prev, opsStep); // B * x_prev
		Vector x_new(x_prev.size(), 0.0);        // новый вектор
		for (size_t i = 0; i < x_new.size(); ++i) {
			x_new[i] = Bx[i] + c[i];             // x_new[i] = (B x_prev)[i] + c[i]
			opsStep.add++;                   
		}

		// Шаг 2: diff = x_new - x_prev, diff_norm = ||diff||_inf
		Vector diffVec(x_prev.size(), 0.0);      // вектор разностей
		for (size_t i = 0; i < diffVec.size(); ++i) {
			diffVec[i] = x_new[i] - x_prev[i];   // diff_i = x_new_i - x_prev_i
			opsStep.add++;                      
		}
		double diffNorm = vecInfNorm(diffVec);   // норма разности

		// Шаг 3: невязка r = A x_new - b (для критерия RESIDUAL и оценки сходимости)
		Ops opsResStep;                          // счётчик операций для невязки на шаге
		Vector r = residual(A, x_new, b, opsResStep); // r = A x_new - b
		double resNorm = vecInfNorm(r);          // ||r||_inf

		// Добавляем операции шага в общий счётчик
		opsTotal.add += opsStep.add + opsResStep.add;
		opsTotal.mul += opsStep.mul + opsResStep.mul;
		opsTotal.divv += opsStep.divv + opsResStep.divv;

		// Печатаем промежуточные результаты, если это выбрано
		if (verbose) {
			cout << "Итерация " << iter << ":\n";
			printVector(x_new, "x^(" + to_string(iter) + ")");
			cout << "  ||x^(" << iter << ") - x^(" << (iter - 1) << ")||_inf = " << diffNorm << "\n";
			cout << "  ||A x^(" << iter << ") - b||_inf = " << resNorm << "\n";
			if (crit == THEORETICAL && eps1_valid) {
				cout << "  eps1 (по теореме) = " << eps1 << "\n";
			}
			cout << "\n";
		}

		// Проверяем критерий остановки
		bool stop = false;                      // флаг остановки
		if (crit == THEORETICAL) {             // критерий 
			if (eps1_valid) {                   // если eps1 корректен
				if (diffNorm < eps1)            // ||x^m - x^(m-1)|| < eps1
					stop = true;                // останавливаемся
			}
			else {                            // если eps1 невалиден (||B||>=1 или <=0)
				if (diffNorm < eps)             // используем простой порог eps
					stop = true;
			}
		}
		else if (crit == SIMPLE_DIFF) {       // простой критерий 
			if (diffNorm < eps)                 // ||x^m - x^(m-1)|| < eps
				stop = true;
		}
		else if (crit == RESIDUAL) {          // критерий по невязке
			if (resNorm < eps)                  // ||A x^m - b||_inf < eps
				stop = true;
		}

		// Обновляем приближения
		x_prev = x_new;                         // x_prev := x_new
		x_cur = x_new;                         // сохраняем текущее приближение

		// Если пора останавливаться — выходим
		if (stop) break;
	}

	// Выводим итог
	cout << "Итерационный процесс завершён.\n";
	cout << "Число итераций: " << iter << "\n\n";
	cout << "Приближённое решение x:\n";
	printVector(x_cur, "x_approx");

	// Итоговая невязка
	Ops opsResFinal;
	Vector rFinal = residual(A, x_cur, b, opsResFinal); // r = A x - b
	double resNormFinal = vecInfNorm(rFinal);           // ||r||_inf
	cout << "Итоговая невязка ||A x - b||_inf = " << resNormFinal << "\n\n";

	// 6. Оценка числа арифметических операций
	cout << "Оценка числа арифметических операций:\n";
	cout << "  сложений/вычитаний: " << opsTotal.add << "\n";
	cout << "  умножений:          " << opsTotal.mul << "\n";
	cout << "  делений:            " << opsTotal.divv << "\n";
	cout << "  всего:              " << opsTotal.total() << "\n";

	// Теоретический подсчёт операций на одну итерацию:
	size_t n = A.size();                           // размерность системы
	long long mul_per_iter = static_cast<long long>(n) * static_cast<long long>(n); // Bx: n^2 умножений
	long long add_per_iter = static_cast<long long>(n) * static_cast<long long>(n)  // Bx: n^2 сложений
		+ static_cast<long long>(n)                              // + n для (Bx + c)
		+ static_cast<long long>(n);                             // + n для diff
	cout << "\nПриблизительно на одну итерацию (без учёта невязки):\n";
	cout << "  умножений ~ " << mul_per_iter << "\n";
	cout << "  сложений  ~ " << add_per_iter << "\n";

	cout << "\nПрограмма завершена.\n";

	return 0;
}