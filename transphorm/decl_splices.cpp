#include <transphorm/decl_splices.h>

#include <transphorm/ast.h>

#include <utility>

static void setCarrier(DeclSplices& splices, std::unique_ptr<Node> DeclSplices::Carriers::*which,
                       std::unique_ptr<Node> splice) {
    if (!splices.carriers) {
        if (!splice) return;
        splices.carriers = std::make_unique<DeclSplices::Carriers>();
    }
    (*splices.carriers).*which = std::move(splice);
    if (!splices.carriers->name && !splices.carriers->type) splices.carriers.reset();
}

void DeclSplices::setName(std::unique_ptr<Node> splice) {
    setCarrier(*this, &Carriers::name, std::move(splice));
}

void DeclSplices::setType(std::unique_ptr<Node> splice) {
    setCarrier(*this, &Carriers::type, std::move(splice));
}

DeclSplices DeclSplices::clone() const {
    DeclSplices copy;
    if (const Node* n = name()) copy.setName(n->clone());
    if (const Node* t = type()) copy.setType(t->clone());
    return copy;
}
