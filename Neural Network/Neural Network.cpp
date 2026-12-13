#include <iostream>
#include <random>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <array>
#include <utility>

using namespace std;

struct EmbRow{
    int token;
    float dim[3];
};

vector<EmbRow> embeddingMatrix;

unordered_map<char, int> CharacterTokens;
vector<char> TokensToCharacter;
string book;

vector<int> BookTokens;

const int ContextLength = 8;
const int BatchSize = 4;

random_device rd;
mt19937 gen(rd());
normal_distribution<float> dist(0.0f, 2.0f);


pair<vector<vector<int>>, vector<vector<int>>> get_batch( const string& split, const vector<int>& trainingData, const vector<int>& valData){
    const vector<int>& data = (split == "train") ? trainingData : valData;

    uniform_int_distribution<int> dist(0, data.size() - ContextLength - 1);

    vector<vector<int>> x;
    vector<vector<int>> y;

    for (int b = 0; b < BatchSize; b++) {
        int i = dist(gen); // Pick one random starting index

        // cut data and add to 2D vector x
        x.emplace_back(data.begin() + i, data.begin() + i + ContextLength);

        // cut data and add to 2D vector y
        y.emplace_back(data.begin() + i + 1, data.begin() + i + ContextLength + 1);
    }

    return {x, y};
}

void TokenizeBook(){
	for (char character : book){
		auto token = CharacterTokens.find(character);

		if (token != CharacterTokens.end())
		{
			BookTokens.push_back(token->second);
		}
	}
}

void AssigningCharTokens()
{
    int index = 0;

    for (char character : book)
    {
        if (CharacterTokens.find(character) == CharacterTokens.end())
        {
            CharacterTokens[character] = index;
            TokensToCharacter.push_back(character);

            index++;
        }
    }
}

string Decoding(const vector<int>& tokens){
    string decoded;

    for (int token : tokens){
        decoded += TokensToCharacter[token];
    }

    return decoded;
}

void ReadingTrainingText()
{
    ifstream my_file("training.txt");

    if (!my_file.is_open()) {
        cerr << "Error: Could not open the file." << endl;
        return;
    }

    book.assign(
        (istreambuf_iterator<char>(my_file)),
        istreambuf_iterator<char>()
    );

    my_file.close();
}

void EmbeddingMatrix(){
    for (const auto& token : CharacterTokens){
        char character = token.first;
        int tokenID = token.second;
        float dim1 = dist(gen);
        float dim2 = dist(gen);
        float dim3 = dist(gen);

        embeddingMatrix.push_back({tokenID, {dim1, dim2, dim3}});
    }
}

int main()
{

    ReadingTrainingText();
    AssigningCharTokens();
	TokenizeBook();
    Decoding(BookTokens);
    EmbeddingMatrix();

	cout << "Vocabulary size: " << CharacterTokens.size() << endl;
    cout << "Book token count: " << BookTokens.size() << endl;

    int n = static_cast<int>(BookTokens.size() * 0.9);
    vector<int> trainingData(BookTokens.begin(), BookTokens.begin()+n);
    vector<int> valData(BookTokens.begin()+n, BookTokens.end());

    auto batch = get_batch("train", trainingData, valData);
    vector<vector<int>> xb = batch.first;
    vector<vector<int>> yb = batch.second;


    for (int b = 0; b < BatchSize; b++) {          // batch dimension
        for (int t = 0; t < ContextLength; t++) {  // time dimension
            
            vector<int> context(xb[b].begin(), xb[b].begin() + t + 1);
            
            int target = yb[b][t];

            cout << "when input is [";
            for (size_t k = 0; k < context.size(); k++) {
                cout << context[k] << (k + 1 < context.size() ? ", " : "");
            }
            cout << "] the target: " << target << "\n";
        }
    }

    return 0;
}

